#pragma once
#include "common.hpp"

// Run a rectangle by tiles. Top segments live in bottom[] until the
// tile below consumes them. Right segments are reused by each tile row.
inline Result tiled(Config c, const char* a, const char* b, int rows, int cols,
                    int row_offset, int col_offset, int tile, int* bottom,
                    const int* incoming, int* outgoing) {
    int nr=ceil_div(rows,tile), nc=ceil_div(cols,tile);
    // The extra entry in each right segment carries the top-left corner
    // needed by the tile immediately to its right.
    std::vector<int> right(size_t(rows)+nr);
    for (int r=0;r<nr;++r) {
        int start=r*tile, height=std::min(tile,rows-start);
        std::copy_n(incoming+start,height+1,right.data()+start+r);
    }
    Result total{};
    #pragma omp parallel
    {
        std::vector<int> previous(size_t(std::min(tile,cols))+1);
        std::vector<int> current(previous.size());
        Result local{};
        for (int d=0;d<nr+nc-1;++d) {
            #pragma omp for schedule(static)
            for (int r=std::max(0,d-nc+1);r<=std::min(d,nr-1);++r) {
                int col=d-r, y=r*tile, x=col*tile;
                int h=std::min(tile,rows-y), w=std::min(tile,cols-x);
                int* edge=right.data()+y+r;
                previous[0]=edge[0];
                std::copy_n(bottom+x+1,w,previous.data()+1);
                edge[0]=previous[w];
                for (int i=1;i<=h;++i) {
                    current[0]=edge[i];
                    for (int j=1;j<=w;++j) {
                        int value=cell(previous[j-1],previous[j],current[j-1],a[y+i],b[x+j],c);
                        current[j]=value;
                        local.add(value,uint64_t(row_offset+y+i-1)*c.m+col_offset+x+j);
                    }
                    edge[i]=current[w];
                    previous.swap(current);
                }
                std::copy_n(previous.data()+1,w,bottom+x+1);
                if (col==nc-1) std::copy_n(edge+1,h,outgoing+y+1);
                if (col==nc-1 && r==0) outgoing[0]=edge[0];
            }
        }
        #pragma omp critical
        total.merge(local);
    }
    return total;
}
