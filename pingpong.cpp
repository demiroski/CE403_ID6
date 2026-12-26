#include <mpi.h>
#include <algorithm>
#include <cstdio>
#include <vector>

int main(int argc,char** argv) {
    MPI_Init(&argc,&argv);
    int rank, size;
    MPI_Comm_rank(MPI_COMM_WORLD,&rank);
    MPI_Comm_size(MPI_COMM_WORLD,&size);
    if (size!=2) {
        if (!rank) std::fprintf(stderr,"Use exactly two MPI ranks.\n");
        MPI_Finalize(); return 1;
    }
    if (!rank) std::puts("bytes,trial,seconds");
    for (int bytes=1;bytes<=16*1024*1024;bytes*=2) {
        std::vector<char> data(bytes);
        int repeats=std::clamp(2000000/bytes,8,1000);
        for (int trial=-1;trial<5;++trial) {
            MPI_Barrier(MPI_COMM_WORLD);
            double start=MPI_Wtime();
            for (int i=0;i<repeats;++i) {
                if (!rank) {
                    MPI_Send(data.data(),bytes,MPI_BYTE,1,0,MPI_COMM_WORLD);
                    MPI_Recv(data.data(),bytes,MPI_BYTE,1,0,MPI_COMM_WORLD,MPI_STATUS_IGNORE);
                } else {
                    MPI_Recv(data.data(),bytes,MPI_BYTE,0,0,MPI_COMM_WORLD,MPI_STATUS_IGNORE);
                    MPI_Send(data.data(),bytes,MPI_BYTE,0,0,MPI_COMM_WORLD);
                }
            }
            if (!rank && trial>=0) std::printf("%d,%d,%.12g\n",bytes,trial,(MPI_Wtime()-start)/(2*repeats));
        }
    }
    MPI_Finalize();
}
