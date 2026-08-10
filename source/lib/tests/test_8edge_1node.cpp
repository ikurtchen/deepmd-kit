#include <sycl/sycl.hpp>
#include <cstdio>
#include <cmath>
#include <vector>
#include <cstdint>

// Test: 8 edges targeting 1 node, with EPT=4 (TILE=64)
// This isolates the moment walk atomics across multiple edges per node
constexpr int N1=8,N2=16,NG=16,EPT=4,BD=4,TILE=64,STRIDE=TILE+4,kThreads=256;

inline float sv(float r,float rmin,float rmax){
  if(r>=rmax)return 0.f;if(r<=rmin)return 1.f;
  float u=(r-rmin)/(rmax-rmin),u2=u*u,u3=u2*u,u4=u2*u2,u5=u4*u;
  return 1.f-6.f*u5+15.f*u4-10.f*u3;
}

struct ET{float radial[TILE],basis[TILE][BD],sw[TILE];int pair_idx[TILE],dst[TILE],run_node[TILE+1],run_begin[TILE+1],run_of[TILE],n_runs;unsigned hm[(TILE+31)/32];};

int main(){
  try{
    sycl::queue q(sycl::gpu_selector_v);
    auto dev=q.get_device();
    std::printf("Device: %s\n",dev.get_info<sycl::info::device::name>().c_str());

    const int64_t n_edge=8,n_node=1,ntypes=1;
    const float rcut=5.f,rcut_smth=0.5f,protection=1.f,inv_nnei=0.25f;
    
    // 8 edges: (1,2,3), (2,3,4), ..., (8,9,10)
    std::vector<float> ev(n_edge*3);
    std::vector<int64_t> ei(n_edge*2);
    std::vector<int64_t> at(n_node,0);
    std::vector<float> da(ntypes*4,0.1f),isd(ntypes*4,1.f);
    std::vector<float> w1(N1),w2(N1*N2),b2(N2),w3(N2*NG),b3(NG),pt(N1,0.f);
    std::vector<int> od(n_edge);
    for(int i=0;i<n_edge;i++){ev[i*3]=i+1.f;ev[i*3+1]=i+2.f;ev[i*3+2]=i+3.f;ei[i]=i;ei[n_edge+i]=0;od[i]=i;}
    for(int i=0;i<N1;i++)w1[i]=1.f+i*0.1f;
    for(int i=0;i<N1*N2;i++)w2[i]=0.5f+(i%7)*0.1f;
    for(int i=0;i<N2;i++)b2[i]=0.01f*i;
    for(int i=0;i<N2*NG;i++)w3[i]=0.3f+(i%11)*0.1f;
    for(int i=0;i<NG;i++)b3[i]=0.02f*i;
    int64_t e_pad=8; // next multiple of EPT=4 >= n_edge=8

    // CPU reference
    std::vector<float> cpu_gr(n_node*BD*NG,0.f);
    for(int ei2=0;ei2<n_edge;ei2++){
      int e=od[ei2];
      float x=ev[e*3],y=ev[e*3+1],z=ev[e*3+2];
      float len=std::sqrt(x*x+y*y+z*z);
      float q=len+protection,sw=sv(len,rcut_smth,rcut);
      float rq=1.f/q,t0=sw*rq,iq2=sw*rq*rq;
      float basis[4]={(t0-da[0])*isd[0],(x*iq2-da[1])*isd[1],(y*iq2-da[2])*isd[2],(z*iq2-da[3])*isd[3]};
      float mm=inv_nnei,radial=basis[0];
      int dst=(int)ei[n_edge+e];
      float h1[N1],h2[N2],g[NG];
      for(int c=0;c<N1;c++)h1[c]=std::tanh(radial*w1[c]+pt[c]);
      for(int c=0;c<N2;c++){float a=b2[c];for(int k=0;k<N1;k++)a+=h1[k]*w2[k*N2+c];h2[c]=a;}
      for(int c=0;c<NG;c++){float a=b3[c];for(int k=0;k<N2;k++)a+=h2[k]*w3[k*NG+c];g[c]=std::tanh(a);}
      for(int c=0;c<NG;c++)for(int k=0;k<BD;k++)cpu_gr[dst*BD*NG+k*NG+c]+=basis[k]*mm*g[c];
    }
    std::printf("CPU gr[k0,c0..3]: %.6f %.6f %.6f %.6f\n",cpu_gr[0],cpu_gr[1],cpu_gr[2],cpu_gr[3]);

    // GPU
    float* d_ev=sycl::malloc_device<float>(n_edge*3,q);
    int64_t* d_ei=sycl::malloc_device<int64_t>(n_edge*2,q);
    bool* d_em=sycl::malloc_device<bool>(n_edge,q);
    int64_t* d_at=sycl::malloc_device<int64_t>(n_node,q);
    float* d_da=sycl::malloc_device<float>(4,q),*d_id=sycl::malloc_device<float>(4,q);
    float* d_w1=sycl::malloc_device<float>(N1,q),*d_w2=sycl::malloc_device<float>(N1*N2,q);
    float* d_b2=sycl::malloc_device<float>(N2,q),*d_w3=sycl::malloc_device<float>(N2*NG,q);
    float* d_b3=sycl::malloc_device<float>(NG,q),*d_pt=sycl::malloc_device<float>(N1,q);
    int* d_od=sycl::malloc_device<int>(n_edge,q);
    float* d_gr=sycl::malloc_device<float>(n_node*BD*NG,q);
    float* d_p2=sycl::malloc_device<float>(N2*e_pad,q);
    float* d_gs=sycl::malloc_device<float>(NG*e_pad,q);

    q.memcpy(d_ev,ev.data(),ev.size()*sizeof(float));
    q.memcpy(d_ei,ei.data(),ei.size()*sizeof(int64_t));
    q.memset(d_em,1,n_edge*sizeof(bool));
    q.memcpy(d_at,at.data(),at.size()*sizeof(int64_t));
    q.memcpy(d_da,da.data(),da.size()*sizeof(float));
    q.memcpy(d_id,isd.data(),isd.size()*sizeof(float));
    q.memcpy(d_w1,w1.data(),w1.size()*sizeof(float));
    q.memcpy(d_w2,w2.data(),w2.size()*sizeof(float));
    q.memcpy(d_b2,b2.data(),b2.size()*sizeof(float));
    q.memcpy(d_w3,w3.data(),w3.size()*sizeof(float));
    q.memcpy(d_b3,b3.data(),b3.size()*sizeof(float));
    q.memcpy(d_pt,pt.data(),pt.size()*sizeof(float));
    q.memcpy(d_od,od.data(),od.size()*sizeof(int));
    q.memset(d_gr,0,n_node*BD*NG*sizeof(float));
    q.memset(d_p2,0,N2*e_pad*sizeof(float));
    q.memset(d_gs,0,NG*e_pad*sizeof(float)).wait();

    constexpr size_t SMEM=sizeof(ET)+(N1>NG?N1:NG)*STRIDE*4+N2*STRIDE*4;
    int64_t n_tiles=1; // (8+63)/64=1

    q.submit([&](sycl::handler& h){
      sycl::local_accessor<char,1> sm(sycl::range<1>(SMEM),h);
      h.parallel_for(sycl::nd_range<1>({size_t(n_tiles*kThreads)},{kThreads}),[=](sycl::nd_item<1> it){
        int tid=it.get_local_id(0),tx=tid%16,ty=tid/16,erow=tx*EPT;
        char* smp=sm.template get_multi_ptr<sycl::access::decorated::no>().get();
        auto& T=*reinterpret_cast<ET*>(smp);
        float* h1=reinterpret_cast<float*>(smp+sizeof(ET));
        float* h2=h1+N1*STRIDE;
        int64_t tile_base=0;
        int rows=n_edge; // min(TILE, n_edge-tile_base) = 8

        // Stage edge
        for(int t=tid;t<TILE;t+=kThreads){
          if(t<rows){int e=d_od[tile_base+t];
            int64_t src=d_ei[e],dst=d_ei[n_edge+e];
            float x=d_ev[e*3],y=d_ev[e*3+1],z=d_ev[e*3+2];
            float len=sycl::sqrt(x*x+y*y+z*z);len+=d_em[e]?0.f:1.f;
            float q=len+protection,sw=sv(len,rcut_smth,rcut);
            float rq=1.f/q,t0=sw*rq,iq2=sw*rq*rq;
            int ct=(int)d_at[dst];float* av=d_da+ct*4,*isd2=d_id+ct*4;
            float mm=inv_nnei;
            T.radial[t]=(t0-av[0])*isd2[0];
            T.basis[t][0]=(t0-av[0])*isd2[0]*mm;
            T.basis[t][1]=(x*iq2-av[1])*isd2[1]*mm;
            T.basis[t][2]=(y*iq2-av[2])*isd2[2]*mm;
            T.basis[t][3]=(z*iq2-av[3])*isd2[3]*mm;
            T.sw[t]=sw;T.pair_idx[t]=0;T.dst[t]=(int)dst;
          }else{T.radial[t]=0.f;for(int k=0;k<BD;k++)T.basis[t][k]=0.f;T.sw[t]=0.f;T.pair_idx[t]=0;T.dst[t]=-1;}
        }
        sycl::group_barrier(it.get_group());

        // CSR scan
        for(int t=tid;t<TILE;t+=kThreads){
          bool head=(t<rows&&(t==0||T.dst[t]!=T.dst[t-1]));
          auto fm=sycl::ext::oneapi::group_ballot(it.get_sub_group(),head);
          unsigned mb=0;fm.extract_bits(mb);
          if((t&31)==0)T.hm[t>>5]=mb;
        }
        sycl::group_barrier(it.get_group());
        const int NW=(TILE+31)/32;
        for(int t=tid;t<TILE;t+=kThreads){
          int r=t,w=r>>5,lane=r&31,idx=0;
          for(int i=0;i<NW;i++)if(i<w)idx+=__builtin_popcount(T.hm[i]);
          idx+=__builtin_popcount(T.hm[w]&((1u<<lane)-1u));
          bool is_head=(r<rows&&(r==0||T.dst[r]!=T.dst[r-1]));
          if(r<rows){T.run_of[r]=is_head?idx:idx-1;if(is_head){T.run_node[idx]=T.dst[r];T.run_begin[idx]=r;}}
          else T.run_of[r]=0;
        }
        if(tid==0){int total=0;for(int i=0;i<NW;i++)total+=__builtin_popcount(T.hm[i]);T.n_runs=total;T.run_begin[total]=rows;}
        sycl::group_barrier(it.get_group());

        // Verify CSR: print n_runs (should be 1 for single dst node across 8 edges)
        // We can't printf from kernel, so just continue

        // Layer1
        constexpr int kB=TILE*N1/4;
        for(int blk=tid;blk<kB;blk+=kThreads){
          int e=(blk*4)/N1,o=(blk*4)%N1;
          float pp0=d_pt[T.pair_idx[e]*N1+o+0],pp1=d_pt[T.pair_idx[e]*N1+o+1];
          float pp2=d_pt[T.pair_idx[e]*N1+o+2],pp3=d_pt[T.pair_idx[e]*N1+o+3];
          float ws0=d_w1[o+0],ws1=d_w1[o+1],ws2=d_w1[o+2],ws3=d_w1[o+3];
          float rv=T.radial[e];
          h1[(o+0)*STRIDE+e]=sycl::tanh(sycl::fma(rv,ws0,pp0));
          h1[(o+1)*STRIDE+e]=sycl::tanh(sycl::fma(rv,ws1,pp1));
          h1[(o+2)*STRIDE+e]=sycl::tanh(sycl::fma(rv,ws2,pp2));
          h1[(o+3)*STRIDE+e]=sycl::tanh(sycl::fma(rv,ws3,pp3));
        }
        sycl::group_barrier(it.get_group());

        // GEMM2 -> h2
        {int c0=ty*4;if(c0<N2){float a[4][EPT]={};
          for(int k=0;k<N1;k++){float ae[EPT];for(int i=0;i<EPT;i++)ae[i]=h1[k*STRIDE+erow+i];
            float wb0=d_w2[k*N2+c0+0],wb1=d_w2[k*N2+c0+1],wb2=d_w2[k*N2+c0+2],wb3=d_w2[k*N2+c0+3];
            for(int i=0;i<EPT;i++){a[0][i]=sycl::fma(ae[i],wb0,a[0][i]);a[1][i]=sycl::fma(ae[i],wb1,a[1][i]);
              a[2][i]=sycl::fma(ae[i],wb2,a[2][i]);a[3][i]=sycl::fma(ae[i],wb3,a[3][i]);}}
          for(int j=0;j<4;j++){int c=c0+j;
            for(int i=0;i<EPT;i++)h2[c*STRIDE+erow+i]=a[j][i]+d_b2[c];}}}
        sycl::group_barrier(it.get_group());

        // GEMM3 -> g
        {int c0=ty*8;if(c0<NG){float a[8][EPT]={};
          for(int k=0;k<N2;k++){float ae[EPT];for(int i=0;i<EPT;i++)ae[i]=h2[k*STRIDE+erow+i];
            float wb0=d_w3[k*NG+c0+0],wb1=d_w3[k*NG+c0+1],wb2=d_w3[k*NG+c0+2],wb3=d_w3[k*NG+c0+3];
            float wb4=d_w3[k*NG+c0+4],wb5=d_w3[k*NG+c0+5],wb6=d_w3[k*NG+c0+6],wb7=d_w3[k*NG+c0+7];
            for(int i=0;i<EPT;i++){a[0][i]=sycl::fma(ae[i],wb0,a[0][i]);a[1][i]=sycl::fma(ae[i],wb1,a[1][i]);
              a[2][i]=sycl::fma(ae[i],wb2,a[2][i]);a[3][i]=sycl::fma(ae[i],wb3,a[3][i]);
              a[4][i]=sycl::fma(ae[i],wb4,a[4][i]);a[5][i]=sycl::fma(ae[i],wb5,a[5][i]);
              a[6][i]=sycl::fma(ae[i],wb6,a[6][i]);a[7][i]=sycl::fma(ae[i],wb7,a[7][i]);}}
          for(int j=0;j<8;j++){int c=c0+j;
            for(int i=0;i<EPT;i++)h1[c*STRIDE+erow+i]=sycl::tanh(a[j][i]+d_b3[c]);}}}
        sycl::group_barrier(it.get_group());

        // Moment walk - proper CSR approach
        {constexpr int kS=kThreads/NG;int c=tid%NG;int sl=tid/kS;
          float* gc=&h1[c*STRIDE];
          int nr=T.n_runs;
          for(int run=0;run<nr;run++){
            int node=T.run_node[run],rb=T.run_begin[run],re=T.run_begin[run+1];
            int span=re-rb,mb=rb+span*sl/kS,me=rb+span*(sl+1)/kS;
            float acc[BD]={};
            for(int r=mb;r<me;r++){float gv=gc[r];
              for(int k=0;k<BD;k++)acc[k]=sycl::fma(T.basis[r][k],gv,acc[k]);}
            if(node>=0&&me>mb){int64_t base=(int64_t)node*BD*NG+c;
              for(int k=0;k<BD;k++)if(acc[k]!=0.f){
                sycl::atomic_ref<float,sycl::memory_order::relaxed,sycl::memory_scope::device,
                  sycl::access::address_space::global_space>at(d_gr[base+k*NG]);at+=acc[k];}}
          }
        }
        sycl::group_barrier(it.get_group());
      });
    }).wait();

    std::vector<float> gres(n_node*BD*NG);
    q.memcpy(gres.data(),d_gr,gres.size()*sizeof(float)).wait();
    std::printf("GPU gr[k0,c0..3]: %.6f %.6f %.6f %.6f\n",gres[0],gres[1],gres[2],gres[3]);
    float md=0.f;
    for(size_t i=0;i<gres.size();i++){float d=std::fabs(gres[i]-cpu_gr[i]);if(d>md)md=d;}
    std::printf("Max diff: %.6f %s\n",md,md<1e-5f?"PASS":"FAIL");

    sycl::free(d_ev,q);sycl::free(d_ei,q);sycl::free(d_em,q);sycl::free(d_at,q);
    sycl::free(d_da,q);sycl::free(d_id,q);sycl::free(d_w1,q);sycl::free(d_w2,q);
    sycl::free(d_b2,q);sycl::free(d_w3,q);sycl::free(d_b3,q);sycl::free(d_pt,q);
    sycl::free(d_od,q);sycl::free(d_gr,q);sycl::free(d_p2,q);sycl::free(d_gs,q);
  }catch(sycl::exception& e){std::printf("ERROR: %s\n",e.what());return 1;}
  return 0;
}