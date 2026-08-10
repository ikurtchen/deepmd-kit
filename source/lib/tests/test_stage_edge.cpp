#include <cstdio>
#include <cmath>
#include <vector>

// ---- Switch function ----
inline float switch_val(float r, float rmin, float rmax) {
  if (r >= rmax) return 0.f;
  if (r <= rmin) return 1.f;
  float u = (r - rmin) / (rmax - rmin);
  float u2 = u * u, u3 = u2 * u, u4 = u2 * u2, u5 = u4 * u;
  return 1.f - 6.f * u5 + 15.f * u4 - 10.f * u3;
}

template <int BASIS_DIM>
void cpu_stage_edge(int e, int64_t n_edge, int ntypes, int one_side,
                    float rcut, float rcut_smth, float protection,
                    const float* edge_vec, const int64_t* edge_index,
                    const char* edge_mask, const int64_t* atype,
                    const float* davg, const float* inv_dstd,
                    float* basis_out, float& sw_out, int& pair_out,
                    int& dst_out, bool& valid_out) {
  const int64_t src = edge_index[e];
  const int64_t dst = edge_index[n_edge + e];
  dst_out = static_cast<int>(dst);
  valid_out = edge_mask[e];
  const int ct = static_cast<int>(atype[dst]);
  const int nt = static_cast<int>(atype[src]);
  const float x = edge_vec[e * 3 + 0];
  const float y = edge_vec[e * 3 + 1];
  const float z = edge_vec[e * 3 + 2];
  float len = std::sqrt(x * x + y * y + z * z);
  len += valid_out ? 0.f : 1.f;
  const float q = len + protection;
  const float sw = switch_val(len, rcut_smth, rcut);
  const float rq = 1.f / q;
  const float t0 = sw * rq, iq2 = sw * rq * rq;
  const float* av = davg + static_cast<int64_t>(ct) * 4;
  const float* isd = inv_dstd + static_cast<int64_t>(ct) * 4;
  basis_out[0] = (t0 - av[0]) * isd[0];
  basis_out[1] = (x * iq2 - av[1]) * isd[1];
  basis_out[2] = (y * iq2 - av[2]) * isd[2];
  basis_out[3] = (z * iq2 - av[3]) * isd[3];
  sw_out = sw;
  pair_out = one_side ? nt : ct * ntypes + nt;
}

int main() {
  constexpr int N1=8, N2=16, NG=16, BASIS_DIM=4;
  int64_t n_edge=32, n_node=8, ntypes=2;
  int one_side=0;
  float rcut=5.0f, rcut_smth=0.5f, protection=1.0f;

  std::vector<float> edge_vec(n_edge*3);
  std::vector<int64_t> edge_idx(n_edge*2);
  std::vector<char> edge_mask(n_edge,1);
  std::vector<int64_t> atype(n_node);
  std::vector<float> davg(ntypes*4, 0.f), inv_dstd(ntypes*4, 1.f);

  auto rf = [](std::vector<float>& v) { for(auto& x:v) x=(float)rand()/RAND_MAX; };
  srand(42); rf(edge_vec);
  for(int i=0;i<n_node;++i) atype[i]=i%ntypes;
  srand(99);
  for(int64_t i=0;i<n_edge;++i){edge_idx[i]=rand()%n_node;edge_idx[n_edge+i]=rand()%n_node;}

  printf("Edge staging test:\n");
  for(int e=0;e<std::min(3L,(int64_t)n_edge);++e){
    float basis[BASIS_DIM]; float sw; int pair_idx,dst; bool valid;
    cpu_stage_edge<BASIS_DIM>(e,n_edge,ntypes,one_side,rcut,rcut_smth,protection,
                              edge_vec.data(),edge_idx.data(),edge_mask.data(),
                              atype.data(),davg.data(),inv_dstd.data(),
                              basis,sw,pair_idx,dst,valid);
    printf("e=%d: src=%lld dst=%d ct=%d nt=%d\n", e, edge_idx[e], dst, (int)atype[dst], (int)atype[edge_idx[e]]);
    printf("  xyz=(%.4f,%.4f,%.4f) len=%.4f sw=%.4f\n",
           edge_vec[e*3],edge_vec[e*3+1],edge_vec[e*3+2],
           std::sqrt(edge_vec[e*3]*edge_vec[e*3]+edge_vec[e*3+1]*edge_vec[e*3+1]+edge_vec[e*3+2]*edge_vec[e*3+2]),
           sw);
    printf("  basis=[%.6f,%.6f,%.6f,%.6f] pair=%d\n",basis[0],basis[1],basis[2],basis[3],pair_idx);
  }
  return 0;
}
