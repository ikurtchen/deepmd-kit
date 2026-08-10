#include <sycl/sycl.hpp>
#include <cstdio>
#include <cmath>
#include <cstdlib>
#include <vector>
#include <cstdint>

// Minimal 1-edge forward pass: CPU vs GPU comparison

constexpr int N1 = 8, N2 = 16, NG = 16, TILE = 4, EPT = 4, BASIS_DIM = 4;
constexpr int STRIDE = TILE + 4;
constexpr int kThreads = 256;

inline float switch_val(float r, float rmin, float rmax) {
  if (r >= rmax) return 0.f;
  if (r <= rmin) return 1.f;
  float u = (r - rmin) / (rmax - rmin);
  float u2 = u * u, u3 = u2 * u, u4 = u2 * u2, u5 = u4 * u;
  return 1.f - 6.f * u5 + 15.f * u4 - 10.f * u3;
}

struct ST {
  float radial; float basis[BASIS_DIM]; float sw; int pair_idx, dst;
};
struct ET {
  float radial[TILE]; float basis[TILE][BASIS_DIM]; float sw[TILE];
  int pair_idx[TILE]; int dst[TILE]; unsigned hm[1];
};

int main() {
  try {
    sycl::queue q(sycl::gpu_selector_v);
    auto dev = q.get_device();
    std::printf("Device: %s\n", dev.get_info<sycl::info::device::name>().c_str());

    const int64_t n_edge = 1;
    const int n_node = 2, ntypes = 1;
    const float rcut = 5.f, rcut_smth = 0.5f, protection = 1.f;
    const float inv_nnei = 0.25f;

    // Host data
    float ev[3] = {1.f, 2.f, 3.f};
    int64_t ei[2] = {0, 0};
    int64_t at[2] = {0, 0};
    float da[4] = {0.1f, 0.1f, 0.1f, 0.1f};
    float isd[4] = {1.f, 1.f, 1.f, 1.f};
    float w1[N1], w2[N1*N2], b2[N2], w3[N2*NG], b3[NG];
    float pt[N1] = {};
    int od[1] = {0};
    
    for(int i=0;i<N1;i++) w1[i]=1.f+i*0.1f;
    for(int i=0;i<N1*N2;i++) w2[i]=0.5f+(i%7)*0.1f;
    for(int i=0;i<N2;i++) b2[i]=0.01f*i;
    for(int i=0;i<N2*NG;i++) w3[i]=0.3f+(i%11)*0.1f;
    for(int i=0;i<NG;i++) b3[i]=0.02f*i;

    // CPU reference
    float cpu_gr[2*BASIS_DIM*NG] = {};
    {
      float x=ev[0],y=ev[1],z=ev[2];
      float len=std::sqrt(x*x+y*y+z*z);
      float q=len+protection;
      float sw=switch_val(len,rcut_smth,rcut);
      float rq=1.f/q, t0=sw*rq, iq2=sw*rq*rq;
      float basis[4];
      basis[0]=(t0-da[0])*isd[0];
      basis[1]=(x*iq2-da[1])*isd[1];
      basis[2]=(y*iq2-da[2])*isd[2];
      basis[3]=(z*iq2-da[3])*isd[3];
      float mm=inv_nnei, radial=basis[0];
      std::printf("CPU basis=[%.6f %.6f %.6f %.6f] sw=%.6f\n",
        basis[0],basis[1],basis[2],basis[3],sw);
      
      float h1[N1], h2[N2], g[NG];
      for(int c=0;c<N1;c++)
        h1[c]=std::tanh(radial*w1[c]+pt[0*N1+c]);
      for(int c=0;c<N2;c++){
        float a=b2[c];
        for(int k=0;k<N1;k++) a+=h1[k]*w2[k*N2+c];
        h2[c]=a;
      }
      for(int c=0;c<NG;c++){
        float a=b3[c];
        for(int k=0;k<N2;k++) a+=h2[k]*w3[k*NG+c];
        g[c]=std::tanh(a);
      }
      for(int c=0;c<NG;c++)
        for(int k=0;k<BASIS_DIM;k++)
          cpu_gr[k*NG+c] += basis[k]*mm*g[c];
      
      std::printf("CPU h1[0..3]: %.6f %.6f %.6f %.6f\n",h1[0],h1[1],h1[2],h1[3]);
      std::printf("CPU h2[0..3]: %.6f %.6f %.6f %.6f\n",h2[0],h2[1],h2[2],h2[3]);
      std::printf("CPU g[0..3]:  %.6f %.6f %.6f %.6f\n",g[0],g[1],g[2],g[3]);
      std::printf("CPU gr[k0]:   %.6f %.6f %.6f %.6f\n",
        cpu_gr[0],cpu_gr[1],cpu_gr[2],cpu_gr[3]);
    }

    // GPU
    float* d_ev=sycl::malloc_device<float>(3,q);
    int64_t* d_ei=sycl::malloc_device<int64_t>(2,q);
    bool* d_em=sycl::malloc_device<bool>(1,q);
    int64_t* d_at=sycl::malloc_device<int64_t>(2,q);
    float* d_da=sycl::malloc_device<float>(4,q);
    float* d_id=sycl::malloc_device<float>(4,q);
    float* d_w1=sycl::malloc_device<float>(N1,q);
    float* d_w2=sycl::malloc_device<float>(N1*N2,q);
    float* d_b2=sycl::malloc_device<float>(N2,q);
    float* d_w3=sycl::malloc_device<float>(N2*NG,q);
    float* d_b3=sycl::malloc_device<float>(NG,q);
    float* d_pt=sycl::malloc_device<float>(N1,q);
    int* d_od=sycl::malloc_device<int>(1,q);
    float* d_gr=sycl::malloc_device<float>(2*BASIS_DIM*NG,q);

    q.memcpy(d_ev,ev,3*sizeof(float));
    q.memcpy(d_ei,ei,2*sizeof(int64_t));
    q.memset(d_em,1,sizeof(bool));
    q.memcpy(d_at,at,2*sizeof(int64_t));
    q.memcpy(d_da,da,4*sizeof(float));
    q.memcpy(d_id,isd,4*sizeof(float));
    q.memcpy(d_w1,w1,N1*sizeof(float));
    q.memcpy(d_w2,w2,N1*N2*sizeof(float));
    q.memcpy(d_b2,b2,N2*sizeof(float));
    q.memcpy(d_w3,w3,N2*NG*sizeof(float));
    q.memcpy(d_b3,b3,NG*sizeof(float));
    q.memcpy(d_pt,pt,N1*sizeof(float));
    q.memcpy(d_od,od,sizeof(int));
    q.memset(d_gr,0,2*BASIS_DIM*NG*sizeof(float)).wait();

    constexpr size_t SMEM = sizeof(ET) + (N1>NG?N1:NG)*STRIDE*4 + N2*STRIDE*4;

    q.submit([&](sycl::handler& h){
      sycl::local_accessor<char,1> sm(sycl::range<1>(SMEM),h);
      h.parallel_for(sycl::nd_range<1>({kThreads},{kThreads}),[=](sycl::nd_item<1> it){
        int tid=it.get_local_id(0), tx=tid%16, ty=tid/16, erow=tx*EPT;
        char* smp=sm.template get_multi_ptr<sycl::access::decorated::no>().get();
        auto& T=*reinterpret_cast<ET*>(smp);
        float* h1=reinterpret_cast<float*>(smp+sizeof(ET));
        float* h2=h1+N1*STRIDE;
        int rows=1;

        // Stage edge
        for(int t=tid;t<TILE;t+=kThreads){
          if(t<rows){
            int e=d_od[t];
            int64_t src=d_ei[e], dst=d_ei[n_edge+e];
            float x=d_ev[e*3],y=d_ev[e*3+1],z=d_ev[e*3+2];
            float len=sycl::sqrt(x*x+y*y+z*z);
            len+=(d_em[e]?0.f:1.f);
            float q=len+protection;
            float sw=switch_val(len,rcut_smth,rcut);
            float rq=1.f/q,t0=sw*rq,iq2=sw*rq*rq;
            int ct=(int)d_at[dst];
            float* av=d_da+ct*4,*isd2=d_id+ct*4;
            float mm=(d_em[e]?1.f:0.f)*inv_nnei;
            T.radial[t]=(t0-av[0])*isd2[0];
            T.basis[t][0]=(t0-av[0])*isd2[0]*mm;
            T.basis[t][1]=(x*iq2-av[1])*isd2[1]*mm;
            T.basis[t][2]=(y*iq2-av[2])*isd2[2]*mm;
            T.basis[t][3]=(z*iq2-av[3])*isd2[3]*mm;
            T.sw[t]=sw;
            T.pair_idx[t]=ct*ntypes+(int)d_at[src];
            T.dst[t]=(int)dst;
          }else{
            T.radial[t]=0.f;
            for(int k=0;k<BASIS_DIM;k++)T.basis[t][k]=0.f;
            T.sw[t]=0.f; T.pair_idx[t]=0; T.dst[t]=-1;
          }
        }
        sycl::group_barrier(it.get_group());

        // Layer1: pair table
        constexpr int kB=TILE*N1/4;
        for(int blk=tid;blk<kB;blk+=kThreads){
          int e=(blk*4)/N1,o=(blk*4)%N1;
          int64_t row=T.pair_idx[e];
          float pp0=d_pt[row*N1+o+0],pp1=d_pt[row*N1+o+1];
          float pp2=d_pt[row*N1+o+2],pp3=d_pt[row*N1+o+3];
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
          for(int k=0;k<N1;k++){float ae[EPT];
            for(int i=0;i<EPT;i++)ae[i]=h1[k*STRIDE+erow+i];
            float wb0=d_w2[k*N2+c0+0],wb1=d_w2[k*N2+c0+1];
            float wb2=d_w2[k*N2+c0+2],wb3=d_w2[k*N2+c0+3];
            for(int i=0;i<EPT;i++){
              a[0][i]=sycl::fma(ae[i],wb0,a[0][i]);
              a[1][i]=sycl::fma(ae[i],wb1,a[1][i]);
              a[2][i]=sycl::fma(ae[i],wb2,a[2][i]);
              a[3][i]=sycl::fma(ae[i],wb3,a[3][i]);}}
          for(int j=0;j<4;j++){int c=c0+j;
            for(int i=0;i<EPT;i++)h2[c*STRIDE+erow+i]=a[j][i]+d_b2[c];}}}
        sycl::group_barrier(it.get_group());

        // GEMM3 -> g (overlay h1)
        {int c0=ty*8;if(c0<NG){float a[8][EPT]={};
          for(int k=0;k<N2;k++){float ae[EPT];
            for(int i=0;i<EPT;i++)ae[i]=h2[k*STRIDE+erow+i];
            float wb0=d_w3[k*NG+c0+0],wb1=d_w3[k*NG+c0+1];
            float wb2=d_w3[k*NG+c0+2],wb3=d_w3[k*NG+c0+3];
            float wb4=d_w3[k*NG+c0+4],wb5=d_w3[k*NG+c0+5];
            float wb6=d_w3[k*NG+c0+6],wb7=d_w3[k*NG+c0+7];
            for(int i=0;i<EPT;i++){
              a[0][i]=sycl::fma(ae[i],wb0,a[0][i]);
              a[1][i]=sycl::fma(ae[i],wb1,a[1][i]);
              a[2][i]=sycl::fma(ae[i],wb2,a[2][i]);
              a[3][i]=sycl::fma(ae[i],wb3,a[3][i]);
              a[4][i]=sycl::fma(ae[i],wb4,a[4][i]);
              a[5][i]=sycl::fma(ae[i],wb5,a[5][i]);
              a[6][i]=sycl::fma(ae[i],wb6,a[6][i]);
              a[7][i]=sycl::fma(ae[i],wb7,a[7][i]);}}
          for(int j=0;j<8;j++){int c=c0+j;
            for(int i=0;i<EPT;i++){
              h1[c*STRIDE+erow+i]=sycl::tanh(a[j][i]+d_b3[c]);}}}}
        sycl::group_barrier(it.get_group());

        // Moment walk: single edge, single node  
        {constexpr int kS=kThreads/NG;int c=tid%NG;int sl=tid/kS;
          float* gc=&h1[c*STRIDE];
          int beg=0,end=1,span=1,mb=beg+span*sl/kS,me=beg+span*(sl+1)/kS;
          float acc[BASIS_DIM]={};
          for(int r=mb;r<me;r++){float gv=gc[r];
            for(int k=0;k<BASIS_DIM;k++)acc[k]=sycl::fma(T.basis[r][k],gv,acc[k]);}
          int node=T.dst[0];
          if(node>=0){
            int64_t base=(int64_t)node*BASIS_DIM*NG + c;
            for(int k=0;k<BASIS_DIM;k++){
              if(acc[k]!=0.f){
                sycl::atomic_ref<float,sycl::memory_order::relaxed,
                  sycl::memory_scope::device,
                  sycl::access::address_space::global_space> at(d_gr[base+k*NG]);
                at+=acc[k];
              }
            }
          }}
        sycl::group_barrier(it.get_group());
      });
    }).wait();

    std::vector<float> gpu_gr(2*BASIS_DIM*NG);
    q.memcpy(gpu_gr.data(),d_gr,gpu_gr.size()*sizeof(float)).wait();

    std::printf("\nGPU gr[k0]: %.6f %.6f %.6f %.6f\n",
      gpu_gr[0],gpu_gr[1],gpu_gr[2],gpu_gr[3]);
    
    float md=0.f;
    for(size_t i=0;i<gpu_gr.size();i++){
      float d=std::fabs(gpu_gr[i]-cpu_gr[i]);
      if(d>md)md=d;
    }
    std::printf("Max diff: %.6f %s\n",md,md<1e-5f?"PASS":"FAIL");

    sycl::free(d_ev,q);sycl::free(d_ei,q);sycl::free(d_em,q);
    sycl::free(d_at,q);sycl::free(d_da,q);sycl::free(d_id,q);
    sycl::free(d_w1,q);sycl::free(d_w2,q);sycl::free(d_b2,q);
    sycl::free(d_w3,q);sycl::free(d_b3,q);sycl::free(d_pt,q);
    sycl::free(d_od,q);sycl::free(d_gr,q);
  }catch(sycl::exception& e){std::printf("SYCL err: %s\n",e.what());return 1;}
  return 0;
}