// Benchmark-only complete actual H-matrix action: vendor per-block GEMM,
// vendor shape-grouped batched GEMM, production packed kernels, dense cuBLAS.
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <stdexcept>
#include <tuple>
#include <vector>
#include "hmatrix_batched.cu"
#define CU(x) do{auto e=(x);if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));}while(0)
#define BL(x) do{auto e=(x);if(e!=CUBLAS_STATUS_SUCCESS)throw std::runtime_error("cuBLAS error "+std::to_string(int(e)));}while(0)
using U=unsigned long long;using Clock=std::chrono::steady_clock;
static_assert(sizeof(Z)==sizeof(cuDoubleComplex)&&sizeof(void*)==8,"native metadata ABI");
Z add(Z a,Z b){return {a.re+b.re,a.im+b.im};}Z multiply(Z a,Z b){return {a.re*b.re-a.im*b.im,a.re*b.im+a.im*b.re};}
double ms(Clock::time_point t){return std::chrono::duration<double,std::milli>(Clock::now()-t).count();}
struct Arena{
 std::vector<void*> pointers;size_t bytes=0,cap=2ull<<30;
 template<class T>T* allocate(size_t n){if(!n)n=1;if(n>cap/sizeof(T)||bytes>cap-n*sizeof(T))throw std::runtime_error("2GiB explicit device budget exhausted");T*p=nullptr;CU(cudaMalloc(&p,n*sizeof(T)));pointers.push_back(p);bytes+=n*sizeof(T);return p;}
 template<class T>T* upload(const std::vector<T>&v){T*p=allocate<T>(v.size());if(!v.empty())CU(cudaMemcpy(p,v.data(),v.size()*sizeof(T),cudaMemcpyHostToDevice));return p;}
 ~Arena(){cudaDeviceSynchronize();for(void*p:pointers)cudaFree(p);}
};
struct Block{U kind,m,n,r,a,b,ci,xi,zi,yi;std::vector<U> rows,cols;};
U integer(std::ifstream&f){U v=0;f.read(reinterpret_cast<char*>(&v),8);if(!f)throw std::runtime_error("truncated block export");return v;}
Z coefficient(std::ifstream&f){Z z{};f.read(reinterpret_cast<char*>(&z),16);if(!f||!std::isfinite(z.re)||!std::isfinite(z.im))throw std::runtime_error("invalid coefficient");return z;}
__global__ void gather(const U*indices,const Z*x,Z*local,U n,U nx,U rhs){U q=U(blockIdx.x)*blockDim.x+threadIdx.x;if(q<nx*rhs)local[q]=x[(q/nx)*n+indices[q%nx]];}
__global__ void scatter_rows(const U*offsets,const U*terms,const Z*local,Z*y,U n,U ny,U rhs){U q=U(blockIdx.x)*blockDim.x+threadIdx.x;if(q>=n*rhs)return;U row=q%n,c=q/n;Z sum={};for(U t=offsets[row];t<offsets[row+1];++t){Z v=local[c*ny+terms[t]];sum.re+=v.re;sum.im+=v.im;}y[q]=sum;}

// One CTA owns one accepted block and up to four RHS columns. Projection stays
// in shared memory until all disjoint private block outputs have been written.
__global__ void fused_lowrank(const U* task,const Z* co,const Z* input,Z* output,U tasks,U nx,U ny,U rhs){
 __shared__ Z projection[32*4];
 const U* t=task+7*blockIdx.x;
 const U m=t[0],n=t[1],rank=t[2],u=t[3],v=t[4],xi=t[5],yi=t[6],first=4*blockIdx.y;
 for(U q=threadIdx.x;q<rank*4;q+=blockDim.x){
  const U r=q%rank,c=first+q/rank;Z z={};
  if(c<rhs)for(U j=0;j<n;++j){Z a=co[v+j*rank+r],b=input[c*nx+xi+j];z.re+=a.re*b.re-a.im*b.im;z.im+=a.re*b.im+a.im*b.re;}
  projection[q]=z;
 }
 __syncthreads();
 for(U q=threadIdx.x;q<m*4;q+=blockDim.x){
  const U row=q%m,c=first+q/m;if(c>=rhs)continue;Z z={};
  for(U r=0;r<rank;++r){Z a=co[u+row*rank+r],b=projection[(c-first)*rank+r];z.re+=a.re*b.re-a.im*b.im;z.im+=a.re*b.im+a.im*b.re;}
  output[c*ny+yi+row]=z;
 }
}

struct Group{int m,k,lda,ldb,ldc; cublasOperation_t op;std::vector<const cuDoubleComplex*>a,b;std::vector<cuDoubleComplex*>c;const cuDoubleComplex**da=nullptr,**db=nullptr;cuDoubleComplex**dc=nullptr;};
cuDoubleComplex* cp(Z*p){return reinterpret_cast<cuDoubleComplex*>(p);}const cuDoubleComplex* cp(const Z*p){return reinterpret_cast<const cuDoubleComplex*>(p);}
double relative(const std::vector<Z>&a,const std::vector<Z>&b){double e=0,n=0;for(size_t i=0;i<a.size();++i){e=std::hypot(e,std::hypot(a[i].re-b[i].re,a[i].im-b[i].im));n=std::hypot(n,std::hypot(b[i].re,b[i].im));}return e/std::max(n,1e-300);}
int main(int argc,char**argv)try{
 if(argc<2)throw std::runtime_error("complete block export path required");bool smoke=argc>2&&std::string(argv[2])=="smoke";const U rank_cap=argc>3?std::stoull(argv[3]):32;if(rank_cap<1||rank_cap>32)throw std::runtime_error("on-chip rank cap must be1..32");
 std::ifstream file(argv[1],std::ios::binary);char magic[8];file.read(magic,8);if(std::string(magic,8)!="B7GRP001")throw std::runtime_error("wrong export magic");
 U n=integer(file),nd=integer(file),nl=integer(file);if(!n||n>1280||nd+nl>20000)throw std::runtime_error("bounded export dimensions exceeded");
 std::vector<Block> blocks;std::vector<Z> coefficients;std::vector<int> indices;std::vector<U> gather_indices;std::vector<std::vector<U>> scatter(n),dense_tasks(n),low_tasks(n);std::vector<U> project_tasks;U nx=0,nz=0,ny=0;
 const auto parsed=Clock::now();
 for(U id=0;id<nd+nl;++id){Block b{};b.kind=integer(file);b.m=integer(file);b.n=integer(file);b.r=integer(file);if(b.kind>1||!b.m||!b.n||b.m>n||b.n>n||b.r>std::min(b.m,b.n)||(b.kind==1&&b.r==0)||b.kind!=(id>=nd))throw std::runtime_error("malformed block shape/order");
  for(U i=0;i<b.m;++i){U v=integer(file);if(v>=n)throw std::runtime_error("invalid row index");b.rows.push_back(v);}for(U j=0;j<b.n;++j){U v=integer(file);if(v>=n)throw std::runtime_error("invalid column index");b.cols.push_back(v);}
  b.a=coefficients.size();U count=b.kind?(b.m+b.n)*b.r:b.m*b.n;if(count>(1ull<<26)||coefficients.size()+count>(1ull<<27))throw std::runtime_error("coefficient budget");for(U j=0;j<count;++j)coefficients.push_back(coefficient(file));b.b=b.a+b.m*b.r;
  b.ci=indices.size();for(U c:b.cols)indices.push_back(int(c));b.xi=nx;b.zi=nz;b.yi=ny;for(U c:b.cols)gather_indices.push_back(c);
  for(U i=0;i<b.m;++i){scatter[b.rows[i]].push_back(b.yi+i);auto&t=b.kind?low_tasks[b.rows[i]]:dense_tasks[b.rows[i]];if(b.kind){t.insert(t.end(),{b.a+i*b.r,b.zi,b.r});}else{t.insert(t.end(),{b.a+i*b.n,b.ci,b.n,1});}}
  if(b.kind)for(U r=0;r<b.r;++r)project_tasks.insert(project_tasks.end(),{b.b+r,b.ci,b.n,b.r});
  nx+=b.n;ny+=b.m;if(b.kind)nz+=b.r;blocks.push_back(b);
 }
 auto flatten=[](const std::vector<std::vector<U>>&rows,U width){std::pair<std::vector<U>,std::vector<U>> result;result.first.push_back(0);for(auto&row:rows){result.second.insert(result.second.end(),row.begin(),row.end());result.first.push_back(result.second.size()/width);}return result;};
 auto dense=flatten(dense_tasks,4),low=flatten(low_tasks,3),reduce=flatten(scatter,1);
 const double parse_ms=ms(parsed);auto reference_start=Clock::now();std::vector<Z> matrix(n*n,Z{});
 for(const auto&b:blocks)for(U i=0;i<b.m;++i)for(U j=0;j<b.n;++j){Z v{};if(!b.kind)v=coefficients[b.a+i*b.n+j];else for(U k=0;k<b.r;++k)v=add(v,multiply(coefficients[b.a+i*b.r+k],coefficients[b.b+j*b.r+k]));matrix[b.cols[j]*n+b.rows[i]]=add(matrix[b.cols[j]*n+b.rows[i]],v);}
 const double dense_reference_ms=ms(reference_start);const auto cold=Clock::now();CU(cudaSetDevice(0));CU(cudaFree(0));const double context_ms=ms(cold);Arena arena;cudaStream_t stream{};CU(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));cublasHandle_t handle{};BL(cublasCreate(&handle));BL(cublasSetStream(handle,stream));void* workspace=arena.allocate<unsigned char>(16ull<<20);BL(cublasSetWorkspace(handle,workspace,16ull<<20));
 cudaFuncAttributes fusion_attributes{};CU(cudaFuncGetAttributes(&fusion_attributes,fused_lowrank));if(fusion_attributes.maxThreadsPerBlock<128||fusion_attributes.sharedSizeBytes>48*1024)throw std::runtime_error("fused resource admission failed");
 std::vector<U> fused_tasks;U fused_blocks=0,fallback_blocks=0;for(const auto&b:blocks)if(b.kind){if(b.r<=rank_cap){fused_tasks.insert(fused_tasks.end(),{b.m,b.n,b.r,b.a,b.b,b.xi,b.yi});++fused_blocks;}else ++fallback_blocks;}
 const auto upload_start=Clock::now();auto*ft=arena.upload(fused_tasks);Z*co=arena.upload(coefficients);auto*ix=arena.upload(indices);auto*gi=arena.upload(gather_indices);auto*doff=arena.upload(dense.first);auto*dt=arena.upload(dense.second);auto*loff=arena.upload(low.first);auto*lt=arena.upload(low.second);auto*pt=arena.upload(project_tasks);auto*soff=arena.upload(reduce.first);auto*st=arena.upload(reduce.second);Z*dm=arena.upload(matrix);CU(cudaDeviceSynchronize());double shared_upload_ms=ms(upload_start);
 const cuDoubleComplex one=make_cuDoubleComplex(1.,0.),zero=make_cuDoubleComplex(0.,0.);
 std::cout<<std::setprecision(17)<<"{\"schema\":\"sonium.cuda2-bem.onchip-gemm/v1\",\"N\":"<<n<<",\"dense_blocks\":"<<nd<<",\"low_rank_blocks\":"<<nl<<",\"parse_task_prepare_ms\":"<<parse_ms<<",\"represented_dense_prepare_ms\":"<<dense_reference_ms<<",\"context_ms\":"<<context_ms<<",\"shared_upload_ms\":"<<shared_upload_ms<<",\"rows\":[";bool comma=false;
 for(U rhs:smoke?std::vector<U>{1}:std::vector<U>{1,16}){
  std::vector<Z> input(n*rhs);U state=173;for(U c=0;c<rhs;++c)for(U i=0;i<n;++i){state=state*6364136223846793005ull+1;double a=double(state>>11)*0x1.0p-53-.5;input[c*n+i]=c%4==0?Z{1.,0.}:c%4==1?Z{double(i==n/3),0.}:c%4==2?Z{std::cos(2.399963229728653*i),std::sin(2.399963229728653*i)}:Z{a,.5-a};}
  std::vector<Z> expected(n*rhs,Z{});for(U c=0;c<rhs;++c)for(U i=0;i<n;++i)for(U j=0;j<n;++j)expected[c*n+i]=add(expected[c*n+i],multiply(matrix[j*n+i],input[c*n+j]));
  Z*x=arena.upload(input),*y=arena.allocate<Z>(n*rhs),*gx=arena.allocate<Z>(nx*rhs),*gz=arena.allocate<Z>(nz*rhs),*gy=arena.allocate<Z>(ny*rhs),*pz=arena.allocate<Z>(nz*rhs);
  auto group_start=Clock::now();std::map<std::tuple<int,int,int>,Group> groups;
  auto add_group=[&](int stage,const Block&b){int m=stage==1?b.r:b.m,k=stage==2?b.r:b.n;auto key=std::make_tuple(stage,m,k);auto&g=groups[key];g.m=m;g.k=k;g.op=stage==1?CUBLAS_OP_N:CUBLAS_OP_T;g.lda=stage==0?b.n:b.r;g.ldb=stage==2?nz:nx;g.ldc=stage==1?nz:ny;g.a.push_back(cp(co+(stage==1?b.b:b.a)));g.b.push_back(cp((stage==2?gz:gx)+(stage==2?b.zi:b.xi)));g.c.push_back(cp((stage==1?gz:gy)+(stage==1?b.zi:b.yi)));};
  for(auto&b:blocks){if(!b.kind)add_group(0,b);else{add_group(1,b);add_group(2,b);}}
  size_t pointer_bytes=0;for(auto&entry:groups){auto&g=entry.second;g.da=arena.upload(g.a);g.db=arena.upload(g.b);g.dc=arena.upload(g.c);pointer_bytes+=g.a.size()*3*sizeof(void*);}
  CU(cudaDeviceSynchronize());const double group_setup_ms=ms(group_start);std::vector<double> errors(5);std::vector<Z> observed(n*rhs);
  auto execute=[&](int arm){
   if(arm==3){BL(cublasZgemm(handle,CUBLAS_OP_N,CUBLAS_OP_N,n,rhs,n,&one,cp(dm),n,cp(x),n,&zero,cp(y),n));}
   else if(arm==2){if(nz)hmatrix_project<<<unsigned((nz*rhs+127)/128),128,0,stream>>>(pt,co,ix,x,pz,n,nz,rhs,0);hmatrix_combine<<<unsigned((n*rhs+127)/128),128,0,stream>>>(doff,dt,loff,lt,co,ix,x,pz,y,n,nz,rhs,0);}
   else{
    gather<<<unsigned((nx*rhs+127)/128),128,0,stream>>>(gi,x,gx,n,nx,rhs);
    if(arm==1||arm==4){for(auto&entry:groups){auto&g=entry.second;const int stage=std::get<0>(entry.first);if(arm==4&&stage>0&&U(stage==1?g.m:g.k)<=rank_cap)continue;BL(cublasZgemmBatched(handle,g.op,CUBLAS_OP_N,g.m,rhs,g.k,&one,g.da,g.lda,g.db,g.ldb,&zero,g.dc,g.ldc,g.a.size()));}}
    else for(auto&b:blocks){if(!b.kind){BL(cublasZgemm(handle,CUBLAS_OP_T,CUBLAS_OP_N,b.m,rhs,b.n,&one,cp(co+b.a),b.n,cp(gx+b.xi),nx,&zero,cp(gy+b.yi),ny));}else{BL(cublasZgemm(handle,CUBLAS_OP_N,CUBLAS_OP_N,b.r,rhs,b.n,&one,cp(co+b.b),b.r,cp(gx+b.xi),nx,&zero,cp(gz+b.zi),nz));BL(cublasZgemm(handle,CUBLAS_OP_T,CUBLAS_OP_N,b.m,rhs,b.r,&one,cp(co+b.a),b.r,cp(gz+b.zi),nz,&zero,cp(gy+b.yi),ny));}}
    if(arm==4&&fused_blocks)fused_lowrank<<<dim3(unsigned(fused_blocks),unsigned((rhs+3)/4)),128,0,stream>>>(ft,co,gx,gy,fused_blocks,nx,ny,rhs);
    scatter_rows<<<unsigned((n*rhs+127)/128),128,0,stream>>>(soff,st,gy,y,n,ny,rhs);
   }CU(cudaGetLastError());CU(cudaStreamSynchronize(stream));
  };
  for(int arm=0;arm<5;++arm){execute(arm);CU(cudaMemcpy(observed.data(),y,observed.size()*sizeof(Z),cudaMemcpyDeviceToHost));errors[arm]=relative(observed,expected);if(!std::isfinite(errors[arm])||errors[arm]>1e-11)throw std::runtime_error("full represented action certificate failed");}
  for(int w=0;w<3;++w)for(int arm=0;arm<5;++arm)execute(arm);
  if(comma)std::cout<<',';comma=true;std::cout<<"{\"onchip_admitted_blocks\":"<<fused_blocks<<",\"fallback_blocks\":"<<fallback_blocks<<",\"rank_cap\":"<<rank_cap<<",\"rhs_tile\":4,\"shared_bytes\":"<<fusion_attributes.sharedSizeBytes<<",\"registers\":"<<fusion_attributes.numRegs<<",\"local_bytes\":"<<fusion_attributes.localSizeBytes<<",\"task_bytes\":"<<fused_tasks.size()*sizeof(U)<<",\"nrhs\":"<<rhs<<",\"shape_groups\":"<<groups.size()<<",\"per_block_vendor_calls\":"<<nd+2*nl<<",\"grouped_vendor_calls\":"<<groups.size()<<",\"gather_scatter_launches\":2,\"group_pointer_bytes\":"<<pointer_bytes<<",\"group_setup_ms\":"<<group_setup_ms<<",\"grouped_temporary_bytes\":"<<(nx+nz+ny)*rhs*sizeof(Z)<<",\"custom_projection_bytes\":"<<nz*rhs*sizeof(Z)<<",\"dense_vendor_matrix_bytes\":"<<matrix.size()*sizeof(Z)<<",\"coexisting_explicit_device_bytes\":"<<arena.bytes<<",\"relative_errors\":[";for(int arm=0;arm<5;++arm){if(arm)std::cout<<',';std::cout<<errors[arm];}std::cout<<"],\"samples\":[";
  const char*names[5]={"per_block_vendor","grouped_vendor","production_custom","whole_dense_vendor","shared_rank_fused"};bool sc=false;for(int r=0;r<(smoke?1:3);++r)for(int t=0;t<(smoke?1:10);++t)for(int z=0;z<5;++z){int arm=(r+t+z)%5;auto start=Clock::now();execute(arm);double time=ms(start);CU(cudaMemcpy(observed.data(),y,observed.size()*sizeof(Z),cudaMemcpyDeviceToHost));double error=relative(observed,expected);if(!std::isfinite(error)||error>1e-11)throw std::runtime_error("timed action residual");if(sc)std::cout<<',';sc=true;std::cout<<"{\"round\":"<<r<<",\"sample\":"<<t<<",\"arm\":\""<<names[arm]<<"\",\"ms\":"<<time<<",\"represented_error\":"<<error<<'}';}std::cout<<"]}";
 }
 std::cout<<"],\"scope\":\"complete represented Hmatrix actions; vendor gather/private outputs/row-owned reduction included; no physical field or automatic dispatch claim\",\"explicit_vendor_workspace_bytes\":16777216,\"manual_device_budget_bytes\":2147483648}\n";BL(cublasDestroy(handle));CU(cudaStreamDestroy(stream));return 0;
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}
