#include <cuda_runtime.h>
#include "common.hpp"
static_assert(sizeof(Result) == 24, "Update device allocation reporting if Result changes");

inline void check(cudaError_t status) {
    if (status!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

template<class T> class Device {
public:
    T* ptr=nullptr;
    explicit Device(size_t count) { check(cudaMalloc(&ptr,count*sizeof(T))); }
    ~Device() { cudaFree(ptr); }
    Device(const Device&)=delete;
    Device& operator=(const Device&)=delete;
};

__global__ void diagonal(Config c, int d, int first, int count,
                         int* current, const int* previous, const int* older,
                         const char* a, const char* b, Result* results) {
    int k=blockIdx.x*blockDim.x+threadIdx.x;
    if (k>=count) return;
    int j=first+k, i=d-j;
    int value=cell(i>1 && j>1 ? older[j-1]:0,i>1 ? previous[j]:0,
                   j>1 ? previous[j-1]:0,a[i],b[j],c);
    current[j]=value;
    results[j-1].add(value,uint64_t(i-1)*c.m+j);
}

__device__ Result warp_reduce(Result result) {
    for (int step=16;step>0;step/=2) {
        Result other;
        other.best=__shfl_down_sync(0xffffffff,result.best,step);
        other.pos=__shfl_down_sync(0xffffffff,(unsigned long long)result.pos,step);
        other.sum=__shfl_down_sync(0xffffffff,result.sum,step);
        if (int(threadIdx.x%32)+step<32) result.merge(other);
    }
    return result;
}

__global__ void tile_wave(Config c, int d, int first, int* bottom, int* right,
                          const char* a, const char* b, Result* results) {
    extern __shared__ int grid[];
    __shared__ Result partial[128];
    int lane=threadIdx.x, width=c.size+1;
    int tr=first+blockIdx.x, tc=d-tr;
    int y=tr*c.size, x=tc*c.size;
    int h=min(c.size,c.n-y), w=min(c.size,c.m-x);
    int* edge=right+y+tr;
    for (int j=lane+1;j<=w;j+=blockDim.x) grid[j]=bottom[x+j];
    for (int i=lane;i<=h;i+=blockDim.x) grid[i*width]=edge[i];
    __syncthreads();
    Result local{};
    for (int anti=2;anti<=h+w;++anti) {
        for (int j=max(1,anti-h)+lane;j<=min(w,anti-1);j+=blockDim.x) {
            int i=anti-j, p=i*width+j;
            int value=cell(grid[p-width-1],grid[p-width],grid[p-1],a[y+i],b[x+j],c);
            grid[p]=value;
            local.add(value,uint64_t(y+i-1)*c.m+x+j);
        }
        __syncthreads();
    }
    for (int j=lane+1;j<=w;j+=blockDim.x) bottom[x+j]=grid[h*width+j];
    for (int i=lane;i<=h;i+=blockDim.x) edge[i]=grid[i*width+w];
#if GPU_VERSION == 2
    local=warp_reduce(local);
    if (lane%32==0) partial[lane/32]=local;
    __syncthreads();
    if (lane<32) {
        local=lane<blockDim.x/32 ? partial[lane]:Result{};
        local=warp_reduce(local);
        if (lane==0) results[tc].merge(local);
    }
#else
    partial[lane]=local;
    __syncthreads();
    for (int step=blockDim.x/2;step>0;step/=2) {
        if (lane<step) partial[lane].merge(partial[lane+step]);
        __syncthreads();
    }
    if (lane==0) results[tc].merge(partial[0]);
#endif
}

__global__ void finalize(const Result* results, int count, Result* output) {
    __shared__ Result partial[8];
    Result local{};
    for (int j=threadIdx.x;j<count;j+=blockDim.x) local.merge(results[j]);
    local=warp_reduce(local);
    if (threadIdx.x%32==0) partial[threadIdx.x/32]=local;
    __syncthreads();
    if (threadIdx.x<32) {
        local=threadIdx.x<8 ? partial[threadIdx.x]:Result{};
        local=warp_reduce(local);
        if (threadIdx.x==0) *output=local;
    }
}

int main(int argc,char** argv) {
    try {
        Config c=config(argc,argv,32);
        bool naive=GPU_VERSION==0;
        if (!naive && c.size>96) throw std::runtime_error("Use CUDA tiles no larger than 96.");
        auto a=sequence(2*c.seed,c.n), b=sequence(2*c.seed+1,c.m);
        int nr=ceil_div(c.n,c.size), nc=ceil_div(c.m,c.size), slots=naive?c.m:nc;
        Device<char> da(a.size()), db(b.size());
        Device<int> edges(naive?3*b.size():b.size()+a.size()+nr);
        Device<Result> results(slots), output(1);
        check(cudaMemcpy(da.ptr,a.data(),a.size(),cudaMemcpyHostToDevice));
        check(cudaMemcpy(db.ptr,b.data(),b.size(),cudaMemcpyHostToDevice));
        cudaEvent_t start, end;
        check(cudaEventCreate(&start)); check(cudaEventCreate(&end));
        check(cudaEventRecord(start));
        check(cudaMemset(results.ptr,0,size_t(slots)*sizeof(Result)));
        check(cudaMemset(edges.ptr,0,(naive?3*b.size():b.size()+a.size()+nr)*sizeof(int)));
        if (naive) {
            for (int d=2;d<=c.n+c.m;++d) {
                int first=std::max(1,d-c.n), count=std::min(c.m,d-1)-first+1;
                diagonal<<<ceil_div(count,128),128>>>(c,d,first,count,
                    edges.ptr+(d%3)*b.size(),edges.ptr+((d-1)%3)*b.size(),
                    edges.ptr+((d-2)%3)*b.size(),da.ptr,db.ptr,results.ptr);
            }
        } else {
            for (int d=0;d<nr+nc-1;++d) {
                int first=std::max(0,d-nc+1), count=std::min(nr-1,d)-first+1;
                tile_wave<<<count,128,size_t(c.size+1)*(c.size+1)*sizeof(int)>>>(
                    c,d,first,edges.ptr,edges.ptr+b.size(),da.ptr,db.ptr,results.ptr);
            }
        }
        check(cudaGetLastError());
        finalize<<<1,256>>>(results.ptr,slots,output.ptr);
        check(cudaEventRecord(end)); check(cudaEventSynchronize(end));
        float milliseconds;
        check(cudaEventElapsedTime(&milliseconds,start,end));
        Result result;
        check(cudaMemcpy(&result,output.ptr,sizeof(result),cudaMemcpyDeviceToHost));
        print(result,c,milliseconds/1000.0);
        check(cudaEventDestroy(start)); check(cudaEventDestroy(end));
    } catch (const std::exception& e) {
        std::fprintf(stderr,"%s\n",e.what()); return 1;
    }
}
