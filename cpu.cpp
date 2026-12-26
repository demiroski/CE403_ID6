#include "tiles.hpp"
#include <omp.h>

int main(int argc,char** argv) {
    try {
        Config c=config(argc,argv,64);
        auto a=sequence(2*c.seed,c.n), b=sequence(2*c.seed+1,c.m);
        Result total{};
        double start=omp_get_wtime();
#if VERSION == 0
        std::vector<int> previous(size_t(c.m)+1), current(previous.size());
        for (int i=1;i<=c.n;++i) {
            for (int j=1;j<=c.m;++j) {
                current[j]=cell(previous[j-1],previous[j],current[j-1],a[i],b[j],c);
                total.add(current[j],uint64_t(i-1)*c.m+j);
            }
            previous.swap(current);
        }
#elif VERSION == 1
        std::vector<int> diagonals[3];
        for (auto& v:diagonals) v.resize(size_t(c.m)+1);
        #pragma omp parallel
        {
            Result local{};
            for (int d=2;d<=c.n+c.m;++d) {
                auto& current=diagonals[d%3];
                const auto& previous=diagonals[(d-1)%3];
                const auto& older=diagonals[(d-2)%3];
                #pragma omp for schedule(static)
                for (int j=std::max(1,d-c.n);j<=std::min(c.m,d-1);++j) {
                    int i=d-j;
                    current[j]=cell(i>1 && j>1 ? older[j-1]:0,
                                    i>1 ? previous[j]:0,j>1 ? previous[j-1]:0,a[i],b[j],c);
                    local.add(current[j],uint64_t(i-1)*c.m+j);
                }
            }
            #pragma omp critical
            total.merge(local);
        }
#else
        std::vector<int> bottom(size_t(c.m)+1), left(size_t(c.n)+1), right(left.size());
        total=tiled(c,a.data(),b.data(),c.n,c.m,0,0,c.size,bottom.data(),left.data(),right.data());
#endif
        print(total,c,omp_get_wtime()-start);
    } catch (const std::exception& e) {
        std::fprintf(stderr,"%s\n",e.what()); return 1;
    }
}
