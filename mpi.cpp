#include "tiles.hpp"
#include <mpi.h>

int main(int argc,char** argv) {
    MPI_Init(&argc,&argv);
    int rank, ranks;
    MPI_Comm_rank(MPI_COMM_WORLD,&rank);
    MPI_Comm_size(MPI_COMM_WORLD,&ranks);
    try {
        Config c=config(argc,argv,128);
        int active=std::min(ranks,c.m);
        int cols=rank<active ? c.m/active+(rank<c.m%active) : 0;
        int offset=int(std::min<int64_t>(c.m,int64_t(rank)*(c.m/active)+std::min(rank,c.m%active)));
        auto a=sequence(2*c.seed,c.n), b=sequence(2*c.seed+1,cols,offset);
        std::vector<int> previous(size_t(cols)+1), current(previous.size());
        std::vector<int> left(size_t(std::min(c.n,c.size))+1), right(left.size());
        MPI_Barrier(MPI_COMM_WORLD);
        double start=MPI_Wtime();
        Result local{};
        if (cols) {
            for (int y=0;y<c.n;) {
                int h=std::min(c.size,c.n-y);
                if (rank>0) MPI_Recv(left.data(),h+1,MPI_INT,rank-1,0,MPI_COMM_WORLD,MPI_STATUS_IGNORE);
#if HYBRID
                local.merge(tiled(c,a.data()+y,b.data(),h,cols,y,offset,64,
                                  previous.data(),left.data(),right.data()));
#else
                right[0]=previous[cols];
                previous[0]=left[0];
                for (int i=1;i<=h;++i) {
                    current[0]=left[i];
                    for (int j=1;j<=cols;++j) {
                        current[j]=cell(previous[j-1],previous[j],current[j-1],a[y+i],b[j],c);
                        local.add(current[j],uint64_t(y+i-1)*c.m+offset+j);
                    }
                    right[i]=current[cols];
                    previous.swap(current);
                }
#endif
                if (rank+1<active) MPI_Send(right.data(),h+1,MPI_INT,rank+1,0,MPI_COMM_WORLD);
                y+=h;
            }
        }
        Result total{};
        MPI_Allreduce(&local.best,&total.best,1,MPI_INT,MPI_MAX,MPI_COMM_WORLD);
        uint64_t candidate=local.pos && local.best==total.best ? local.pos:UINT64_MAX;
        MPI_Reduce(&candidate,&total.pos,1,MPI_UINT64_T,MPI_MIN,0,MPI_COMM_WORLD);
        // Use a 64-bit accumulator for the MPI sum, then reduce modulo 2^32.
        uint64_t sum=local.sum, global_sum=0;
        MPI_Reduce(&sum,&global_sum,1,MPI_UINT64_T,MPI_SUM,0,MPI_COMM_WORLD);
        total.sum=uint32_t(global_sum);
        double elapsed=MPI_Wtime()-start, longest=0;
        MPI_Reduce(&elapsed,&longest,1,MPI_DOUBLE,MPI_MAX,0,MPI_COMM_WORLD);
        if (rank==0) print(total,c,longest);
    } catch (const std::exception& e) {
        if (!rank) std::fprintf(stderr,"%s\n",e.what());
        MPI_Abort(MPI_COMM_WORLD,1);
    }
    MPI_Finalize();
}
