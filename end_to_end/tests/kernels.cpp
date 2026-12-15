#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <vector>
extern "C" void qwen3_gqa2(const float*,const std::uint64_t*,const std::uint64_t*,
                          const std::uint64_t*,int,int,float*);
extern "C" void qwen3_w8_gemv(const float*,const std::int8_t*,const float*,int,int,float*);

static std::uint32_t bits(float f) {std::uint32_t u; std::memcpy(&u,&f,4); return u;}
static float f32(std::uint32_t u) {float f; std::memcpy(&f,&u,4); return f;}

#if !defined(GEMV_ONLY)
int gqa() {
    int total=0;
#ifdef GQA_SMOKE
    const int lengths[] = {17,64};
#else
    const int lengths[] = {1,3,4,5,17,64,512};
#endif
    for (const int n:lengths) for (int mode=0;mode<3;++mode) {
        const bool k8=mode==1,v8=mode!=0;
        // Allocate to declared interface depths for RTL co-simulation.
        std::vector<std::uint64_t> k(16384),v(16384),s(512);
        std::vector<double> kd(n*128),vd(n*128);
        float q[256],out[256];
        for (int c=0;c<256;++c) q[c]=std::sin(0.13f*c);
        for (int row=0;row<n;++row) {
            const float ks=0.0125f*(1+row%9), vs=0.025f*(1+row%5);
            if (mode==1) s[row]=bits(ks)|(std::uint64_t(bits(vs))<<32);
            if (mode==2) s[row/2]|=std::uint64_t(bits(vs))<<(32*(row%2));
            for (int d=0;d<128;++d) {
                const int i=row*128+d;
                const int a=(i*17%57)-28,b=(i*11%45)-22;
                const auto ka=bits(a/16.0f)>>16, vb=bits(b/8.0f)>>16;
                kd[i]=k8 ? double(a)*ks : f32(ka<<16);
                vd[i]=v8 ? double(b)*vs : f32(vb<<16);
                if (k8) k[i/8]|=std::uint64_t(std::uint8_t(a))<<(8*(i%8));
                else k[i/4]|=std::uint64_t(ka)<<(16*(i%4));
                if (v8) v[i/8]|=std::uint64_t(std::uint8_t(b))<<(8*(i%8));
                else v[i/4]|=std::uint64_t(vb)<<(16*(i%4));
            }
        }
        qwen3_gqa2(q,k.data(),v.data(),s.data(),n,mode,out);
        for (int h=0;h<2;++h) {
            std::vector<double> scores(n);
            double m=-1e100,den=0;
            for (int r=0;r<n;++r) {
                for (int d=0;d<128;++d) scores[r]+=q[h*128+d]*kd[r*128+d]/std::sqrt(128.0);
                m=std::max(m,scores[r]);
            }
            for (auto& x:scores) {x=std::exp(x-m); den+=x;}
            for (int d=0;d<128;++d) {
                double ref=0;
                for (int r=0;r<n;++r) ref+=scores[r]*vd[r*128+d]/den;
                if (!(std::abs(ref-out[h*128+d])<1e-4)) return 1;
            }
        }
        ++total;
    }
    std::cout<<"PASS: "<<total<<" GQA cases\n";
    return 0;
}

#endif
#if !defined(GQA_ONLY)
int gemv() {
    float x[4096]={},s[256]={},y[256]={};
    std::vector<std::int8_t> w(256*4096);
    for (int cols:{8,128,1024,2048,3072,4096}) for(int rows:{1,19,256}) {
        for (int c=0;c<cols;++c) x[c]=0.07f*std::sin(c*1.41f);
        for (int r=0;r<rows;++r) {
            s[r]=0.002f*(1+r%11);
            for (int c=0;c<cols;++c) w[r*cols+c]=(r*91+c*13)%255-127;
        }
        qwen3_w8_gemv(x,w.data(),s,rows,cols,y);
        for (int r=0;r<rows;++r) {
            double reference=0;
            for(int c=0;c<cols;++c) reference+=double(x[c])*w[r*cols+c];
            if (!(std::abs(reference*s[r]-y[r])<1e-4)) return 1;
        }
    }
    std::cout<<"PASS: 18 GEMV cases\n";
    return 0;
}

#endif

int main() {
#ifdef GQA_ONLY
    return gqa();
#elif defined(GEMV_ONLY)
    return gemv();
#else
    return gqa() || gemv();
#endif
}
