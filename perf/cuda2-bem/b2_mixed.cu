// Optional standalone CUDA experiment: actual HCA factors, c32 storage, c64 sums.
// Build: nvcc -O3 -std=c++17 perf/cuda2-bem/b2_mixed.cu -o "$HOME/tmp/cuda2-bem/b2-mixed"
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>
#define CU(call) do { auto status=(call);if(status!=cudaSuccess){std::cerr<<#call<<": "<<cudaGetErrorString(status)<<"\n";std::exit(2);} }while(0)
struct D{uint64_t m,n,r,u,v,x,z,y;double su,sv;};
struct Task{uint64_t block,local;};
__device__ double2 load(double2 z,double){return z;}
__device__ double2 load(float2 z,double scale){return make_double2(double(z.x)*scale,double(z.y)*scale);}
__device__ double2 mul(double2 a,double2 b){return make_double2(a.x*b.x-a.y*b.y,a.x*b.y+a.y*b.x);}
template<class T> __global__ void projection(const D* descriptors,const Task* tasks,const T* factors,const double2* x,double2* z,uint64_t nr,uint64_t nx,uint64_t rhs){
 uint64_t q=uint64_t(blockIdx.x)*blockDim.x+threadIdx.x;if(q>=nr*rhs)return;uint64_t column=q/nr;Task task=tasks[q%nr];D d=descriptors[task.block];double2 sum=make_double2(0.,0.);
 for(uint64_t j=0;j<d.n;++j){double2 v=load(factors[d.v+j*d.r+task.local],d.sv);double2 t=mul(v,x[column*nx+d.x+j]);sum.x+=t.x;sum.y+=t.y;}z[q]=sum;
}
template<class T> __global__ void combine(const D* descriptors,const Task* tasks,const T* factors,const double2* z,double2* y,uint64_t ny,uint64_t nr,uint64_t rhs){
 uint64_t q=uint64_t(blockIdx.x)*blockDim.x+threadIdx.x;if(q>=ny*rhs)return;uint64_t column=q/ny;Task task=tasks[q%ny];D d=descriptors[task.block];double2 sum=make_double2(0.,0.);
 for(uint64_t j=0;j<d.r;++j){double2 u=load(factors[d.u+task.local*d.r+j],d.su);double2 t=mul(u,z[column*nr+d.z+j]);sum.x+=t.x;sum.y+=t.y;}y[q]=sum;
}
template<class T>T* allocate(size_t n){T* pointer=nullptr;CU(cudaMalloc(&pointer,n*sizeof(T)));return pointer;}
template<class T>T* upload(const std::vector<T>& data){T* p=allocate<T>(data.size());CU(cudaMemcpy(p,data.data(),data.size()*sizeof(T),cudaMemcpyHostToDevice));return p;}
static uint64_t integer(std::ifstream& file){uint64_t n;file.read(reinterpret_cast<char*>(&n),8);if(!file)throw std::runtime_error("truncated factor file");return n;}
int main(int argc,char**argv){try{
 if(argc!=2)throw std::runtime_error("factor file argument required");std::ifstream file(argv[1],std::ios::binary);char magic[8];file.read(magic,8);if(std::string(magic,8)!="B2MIXED1")throw std::runtime_error("invalid factor file magic");
 uint64_t blocks=integer(file);if(blocks==0||blocks>4096)throw std::runtime_error("invalid block count");std::vector<D> descriptors;std::vector<double2> original;std::vector<Task> project_tasks,row_tasks;uint64_t nx=0,nr=0,ny=0;
 for(uint64_t b=0;b<blocks;++b){uint64_t m=integer(file),n=integer(file),r=integer(file);if(!m||!n||!r||m>512||n>512||r>256||original.size()+(m+n)*r>(1ull<<26))throw std::runtime_error("bounded factor dimensions exceeded");D d{m,n,r,uint64_t(original.size()),uint64_t(original.size()+m*r),nx,nr,ny,1.,1.};for(uint64_t j=0;j<(m+n)*r;++j){double2 z;file.read(reinterpret_cast<char*>(&z),16);if(!file||!std::isfinite(z.x)||!std::isfinite(z.y))throw std::runtime_error("invalid factor value");original.push_back(z);}descriptors.push_back(d);for(uint64_t j=0;j<r;++j)project_tasks.push_back({b,j});for(uint64_t j=0;j<m;++j)row_tasks.push_back({b,j});nx+=n;nr+=r;ny+=m;}
 if((nx+nr+2*ny)*64*16+original.size()*24>(8ull<<30))throw std::runtime_error("8GiB benchmark resource limit exceeded");
 CU(cudaSetDevice(0));cudaDeviceProp prop;CU(cudaGetDeviceProperties(&prop,0));cudaEvent_t start,end;CU(cudaEventCreate(&start));CU(cudaEventCreate(&end));std::cout<<"{\"schema\":\"sonium.cuda2-bem.mixed-storage/v1\",\"device\":\""<<prop.name<<"\",\"blocks\":"<<blocks<<",\"factor_count\":"<<original.size()<<",\"c64_factor_bytes\":"<<original.size()*16<<",\"c32_factor_bytes\":"<<original.size()*8<<",\"rows\":[";bool first=true;
 auto* pt=upload(project_tasks);auto* rt=upload(row_tasks);
 for(int stress=0;stress<2;++stress){auto desc=descriptors;auto factors=original;std::vector<float2> packed(factors.size());
  for(auto& d:desc){double a=stress?1e150:1.,b=stress?1e-150:1.;d.su=0.;d.sv=0.;for(uint64_t j=0;j<d.m*d.r;++j){auto& z=factors[d.u+j];z.x*=a;z.y*=a;d.su=std::max(d.su,std::max(std::abs(z.x),std::abs(z.y)));}for(uint64_t j=0;j<d.n*d.r;++j){auto& z=factors[d.v+j];z.x*=b;z.y*=b;d.sv=std::max(d.sv,std::max(std::abs(z.x),std::abs(z.y)));}if(d.su==0.)d.su=1.;if(d.sv==0.)d.sv=1.;for(uint64_t j=0;j<d.m*d.r;++j){auto z=factors[d.u+j];packed[d.u+j]=make_float2(float(z.x/d.su),float(z.y/d.su));}for(uint64_t j=0;j<d.n*d.r;++j){auto z=factors[d.v+j];packed[d.v+j]=make_float2(float(z.x/d.sv),float(z.y/d.sv));}}
  auto* ds=upload(desc);auto* f64=upload(factors);auto* f32=upload(packed);
  for(uint64_t rhs:{1,4,16,64}){std::vector<double2> input(nx*rhs);uint64_t seed=123456789;
   auto random=[&seed](){seed=seed*6364136223846793005ull+1;return double(seed>>11)*0x1.0p-53-.5;};
   for(uint64_t column=0;column<rhs;++column){for(const auto& d:desc){for(uint64_t j=0;j<d.n;++j){double2 value;if(column%4==0)value=make_double2(1.,0.);else if(column%4==1)value=make_double2(j==d.n/3?1.:0.,0.);else if(column%4==2)value=make_double2(std::cos(2.399963229728653*double(j)),std::sin(2.399963229728653*double(j)));else value=make_double2(random(),random());input[column*nx+d.x+j]=value;}}}auto* x=upload(input);auto* z=allocate<double2>(nr*rhs);auto* y64=allocate<double2>(ny*rhs);auto* y32=allocate<double2>(ny*rhs);std::vector<double> times64,times32;
   for(int round=0;round<=3;++round){int count=round==0?3:10;for(int sample=0;sample<count;++sample){for(int order=0;order<2;++order){int path=(order+sample+round)%2;CU(cudaEventRecord(start));if(path==0){projection<<<unsigned((nr*rhs+127)/128),128>>>(ds,pt,f64,x,z,nr,nx,rhs);combine<<<unsigned((ny*rhs+127)/128),128>>>(ds,rt,f64,z,y64,ny,nr,rhs);}else{projection<<<unsigned((nr*rhs+127)/128),128>>>(ds,pt,f32,x,z,nr,nx,rhs);combine<<<unsigned((ny*rhs+127)/128),128>>>(ds,rt,f32,z,y32,ny,nr,rhs);}CU(cudaGetLastError());CU(cudaEventRecord(end));CU(cudaEventSynchronize(end));float ms;CU(cudaEventElapsedTime(&ms,start,end));if(round>0)(path?times32:times64).push_back(ms);}}}
   std::vector<double2> a(ny*rhs),b(ny*rhs);CU(cudaMemcpy(a.data(),y64,a.size()*16,cudaMemcpyDeviceToHost));CU(cudaMemcpy(b.data(),y32,b.size()*16,cudaMemcpyDeviceToHost));double error=0.,reference=0.,maximum=0.;for(uint64_t i=0;i<a.size();++i){double e=std::hypot(a[i].x-b[i].x,a[i].y-b[i].y);error=std::hypot(error,e);reference=std::hypot(reference,std::hypot(a[i].x,a[i].y));maximum=std::max(maximum,e);}double relative=error/std::max(reference,std::numeric_limits<double>::min());if(!std::isfinite(relative)||relative>1e-5)throw std::runtime_error("mixed factor accuracy budget failed");
   // Independent host c64 two-factor action, rather than only comparing two GPU templates.
   double cpu_norm=0.,cpu_error=0.;
   for(uint64_t column=0;column<rhs;++column){for(const auto& d:desc){std::vector<double2> projected(d.r,make_double2(0.,0.));for(uint64_t k=0;k<d.r;++k){for(uint64_t j=0;j<d.n;++j){auto v=factors[d.v+j*d.r+k],p=input[column*nx+d.x+j];projected[k].x+=v.x*p.x-v.y*p.y;projected[k].y+=v.x*p.y+v.y*p.x;}}
    for(uint64_t i=0;i<d.m;++i){double2 expected=make_double2(0.,0.);for(uint64_t k=0;k<d.r;++k){auto u=factors[d.u+i*d.r+k],p=projected[k];expected.x+=u.x*p.x-u.y*p.y;expected.y+=u.x*p.y+u.y*p.x;}auto got=a[column*ny+d.y+i];cpu_norm=std::hypot(cpu_norm,std::hypot(expected.x,expected.y));cpu_error=std::hypot(cpu_error,std::hypot(expected.x-got.x,expected.y-got.y));}}}
   double independent=cpu_error/std::max(cpu_norm,std::numeric_limits<double>::min());if(!std::isfinite(independent)||independent>1e-11)throw std::runtime_error("independent CPU action certificate failed");
   if(!first)std::cout<<",";first=false;std::cout<<"{\"nrhs\":"<<rhs<<",\"factor_scale_stress\":"<<stress<<",\"relative_c64_action_error\":"<<relative<<",\"independent_cpu_c64_error\":"<<independent<<",\"max_absolute_error\":"<<maximum<<",\"budget\":1e-5,\"c64_ms\":[";for(size_t i=0;i<times64.size();++i){if(i)std::cout<<",";std::cout<<times64[i];}std::cout<<"],\"scaled_c32_ms\":[";for(size_t i=0;i<times32.size();++i){if(i)std::cout<<",";std::cout<<times32[i];}std::cout<<"]}";
   CU(cudaFree(x));CU(cudaFree(z));CU(cudaFree(y64));CU(cudaFree(y32));
  }CU(cudaFree(ds));CU(cudaFree(f64));CU(cudaFree(f32));
 }std::cout<<"],\"scope\":\"local actions of actual HCA blocks; constant/localized/oscillatory/LCG probes; event-timed kernels; no production mixed-storage dispatch\"}\n";CU(cudaFree(pt));CU(cudaFree(rt));CU(cudaEventDestroy(start));CU(cudaEventDestroy(end));return 0;
 }catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 2;}}
