// Bounded orientation-cache study on one actual accepted production block.
#include <set>
#define main complete_onchip_probe_main
#include "b7-b2-onchip.cu"
#undef main
__global__ void lazy_action(const Z*co,const U*rows,const U*cols,const Z*x,Z*y,U m,U n,U r,U u,U v,U rhs,U stride,U offset,int conjugate){
 __shared__ Z z[32*4];const U first=4*blockIdx.x;
 for(U q=threadIdx.x;q<r*4;q+=blockDim.x){const U k=q%r,c=first+q/r;Z sum={};if(c<rhs)for(U j=0;j<n;++j){Z a=co[v+j*r+k],b=x[(c*1280+cols[j])*stride+offset];if(conjugate)a.im=-a.im;sum.re+=a.re*b.re-a.im*b.im;sum.im+=a.re*b.im+a.im*b.re;}z[q]=sum;}
 __syncthreads();
 for(U q=threadIdx.x;q<m*4;q+=blockDim.x){const U i=q%m,c=first+q/m;if(c>=rhs)continue;Z sum={};for(U k=0;k<r;++k){Z a=co[u+i*r+k],b=z[(c-first)*r+k];if(conjugate)a.im=-a.im;sum.re+=a.re*b.re-a.im*b.im;sum.im+=a.re*b.im+a.im*b.re;}y[(c*1280+rows[i])*stride+offset]=sum;}
}
int main(int argc,char**argv)try{
 if(argc<2)throw std::runtime_error("actual block export required");const bool smoke=argc>2&&std::string(argv[2])=="smoke";
 std::ifstream f(argv[1],std::ios::binary);char magic[8];f.read(magic,8);if(std::string(magic,8)!="B7GRP001")throw std::runtime_error("bad export");const U N=integer(f),nd=integer(f),nl=integer(f);if(!N||N>1280||nd+nl>20000)throw std::runtime_error("bounded shape");
 Block selected{};std::vector<Z> base;U selected_id=0;
 for(U id=0;id<nd+nl;++id){Block b{};b.kind=integer(f);b.m=integer(f);b.n=integer(f);b.r=integer(f);if(b.kind>1||!b.m||!b.n||b.m>N||b.n>N||b.r>std::min(b.m,b.n)||b.kind!=(id>=nd))throw std::runtime_error("bad block");for(U i=0;i<b.m;++i){U v=integer(f);if(v>=N)throw std::runtime_error("bad row");b.rows.push_back(v);}for(U i=0;i<b.n;++i){U v=integer(f);if(v>=N)throw std::runtime_error("bad col");b.cols.push_back(v);}U count=b.kind?(b.m+b.n)*b.r:b.m*b.n;std::vector<Z> c;for(U i=0;i<count;++i)c.push_back(coefficient(f));if(b.kind&&b.r&&b.r<=32&&c.size()>base.size()){selected=b;base=std::move(c);selected_id=id;}}
 if(base.empty())throw std::runtime_error("no admitted actual lowrank block");
 if(std::set<U>(selected.rows.begin(),selected.rows.end()).size()!=selected.rows.size()||std::set<U>(selected.cols.begin(),selected.cols.end()).size()!=selected.cols.size())throw std::runtime_error("duplicate maps");
 CU(cudaSetDevice(0));Arena arena;cudaStream_t stream{};CU(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));Z* original=arena.upload(base);auto*rows=arena.upload(selected.rows);auto*cols=arena.upload(selected.cols);U m=selected.m,n=selected.n,r=selected.r;
 auto cache=[&](){std::vector<Z> values=base;for(Z&v:values)v.im=-v.im;return arena.upload(values);};
 auto start=Clock::now();Z* eager=cache();double eager_ms=ms(start);Z*lazy=nullptr;double lazy_ms=0;
 cudaFuncAttributes attributes{};CU(cudaFuncGetAttributes(&attributes,lazy_action));if(attributes.maxThreadsPerBlock<128||attributes.sharedSizeBytes>48*1024)throw std::runtime_error("resource admission");
 std::cout<<std::setprecision(17)<<"{\"schema\":\"sonium.cuda2-bem.lazy-orientation/v1\",\"N\":"<<N<<",\"selected_block\":"<<selected_id<<",\"rows\":"<<m<<",\"columns\":"<<n<<",\"rank\":"<<r<<",\"eager_H_cache_setup_ms\":"<<eager_ms<<",\"each_H_cache_factor_bytes\":"<<base.size()*sizeof(Z)<<",\"lazy_cache_bytes_before_H\":0,\"transpose_extra_factor_bytes\":0,\"registers\":"<<attributes.numRegs<<",\"local_bytes\":"<<attributes.localSizeBytes<<",\"shared_bytes\":"<<attributes.sharedSizeBytes<<",\"rows_data\":[";bool comma=false;
 for(U rhs:smoke?std::vector<U>{1}:std::vector<U>{1,16}){
  const U count=1280*rhs;std::vector<Z>x(count),padded(2*count+7,Z{13.,-7.});for(U i=0;i<count;++i){x[i]={std::cos(.173*i),std::sin(.413*i)};padded[2*i+3]=x[i];}Z*dx=arena.upload(x),*dv=arena.upload(padded),*out=arena.allocate<Z>(padded.size());
  for(int orientation=0;orientation<3;++orientation){const bool reverse=orientation>0;const U M=reverse?n:m,K=reverse?m:n,u=reverse?m*r:0,v=reverse?0:m*r;const auto& rr=reverse?selected.cols:selected.rows;const auto&cc=reverse?selected.rows:selected.cols;auto*dr=reverse?cols:rows;auto*dc=reverse?rows:cols;
   auto expected=[&](bool view){std::vector<Z> ref(view?padded.size():x.size(),Z{13.,-7.});for(U c=0;c<rhs;++c)for(U i=0;i<M;++i){Z sum={};for(U j=0;j<K;++j){Z a={};for(U k=0;k<r;++k)a=add(a,multiply(base[u+i*r+k],base[v+j*r+k]));if(orientation==2)a.im=-a.im;sum=add(sum,multiply(a,x[c*1280+cc[j]]));}ref[(c*1280+rr[i])*(view?2:1)+(view?3:0)]=sum;}return ref;};
   auto reference=expected(true),contiguous=expected(false);std::vector<Z> initial(padded.size(),Z{13.,-7.}),observed(padded.size());
   auto execute=[&](int arm){if(orientation==2&&arm==2&&!lazy){auto begin=Clock::now();lazy=cache();lazy_ms=ms(begin);}bool view=arm!=3;Z*co=orientation==2&&arm==1?eager:orientation==2&&arm==2?lazy:original;int conj=orientation==2&&(arm==0||arm==3);lazy_action<<<unsigned((rhs+3)/4),128,0,stream>>>(co,dr,dc,view?dv:dx,out,M,K,r,u,v,rhs,view?2:1,view?3:0,conj);CU(cudaGetLastError());CU(cudaStreamSynchronize(stream));};
   auto check=[&](int arm){CU(cudaMemcpy(observed.data(),out,padded.size()*sizeof(Z),cudaMemcpyDeviceToHost));auto&ref=arm==3?contiguous:reference;std::vector<bool> written(observed.size(),false);for(U c=0;c<rhs;++c)for(U i=0;i<M;++i)written[(c*1280+rr[i])*(arm==3?1:2)+(arm==3?0:3)]=true;double error=0,norm=0;for(U i=0;i<observed.size();++i){Z want=i<ref.size()?ref[i]:Z{13.,-7.};if(!written[i]){if(observed[i].re!=13.||observed[i].im!=-7.)throw std::runtime_error("padding mutation");continue;}error=std::hypot(error,std::hypot(observed[i].re-want.re,observed[i].im-want.im));norm=std::hypot(norm,std::hypot(want.re,want.im));}double e=error/std::max(norm,1e-300);if(!std::isfinite(e)||e>1e-11){std::cerr<<std::setprecision(17)<<"parity orientation="<<orientation<<" rhs="<<rhs<<" arm="<<arm<<" relative="<<e<<" norm="<<norm<<" error="<<error<<"\n";throw std::runtime_error("orientation/view parity");};return e;};
   auto reset=[&](){CU(cudaMemcpy(out,initial.data(),initial.size()*sizeof(Z),cudaMemcpyHostToDevice));};
   double maximum_error=0;for(int arm=0;arm<4;++arm){reset();execute(arm);maximum_error=std::max(maximum_error,check(arm));}for(int w=0;w<3;++w)for(int arm=0;arm<4;++arm){reset();execute(arm);}
   if(comma)std::cout<<',';comma=true;std::cout<<"{\"nrhs\":"<<rhs<<",\"orientation\":\""<<(orientation==0?"F":orientation==1?"T":"H")<<"\",\"maximum_error\":"<<maximum_error<<",\"samples\":[";bool sc=false;const char*names[4]={"conjugate_aware_view","eager_cache_view","lazy_cache_view","conjugate_aware_contiguous"};
   for(int round=0;round<(smoke?1:3);++round)for(int sample=0;sample<(smoke?1:10);++sample)for(int z=0;z<4;++z){int arm=(round+sample+z)%4;reset();auto begin=Clock::now();execute(arm);double time=ms(begin);maximum_error=std::max(maximum_error,check(arm));if(sc)std::cout<<',';sc=true;std::cout<<"{\"round\":"<<round<<",\"sample\":"<<sample<<",\"arm\":\""<<names[arm]<<"\",\"ms\":"<<time<<'}';}std::cout<<"]}";
  }
 }
 std::cout<<"],\"lazy_first_H_cache_setup_ms\":"<<lazy_ms<<",\"coexisting_explicit_device_bytes\":"<<arena.bytes<<",\"manual_device_budget_bytes\":2147483648,\"scope\":\"one actual accepted production block; F/T/H with original CPU factor oracle and padded-strided/contiguous inputs; sentinel reset and certificate D2H outside all arm timers; no full operator/physical/native frontend timing claim\"}\n";CU(cudaStreamDestroy(stream));return 0;
}catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}
