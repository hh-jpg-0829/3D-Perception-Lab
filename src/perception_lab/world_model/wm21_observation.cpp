// First-surface-limited 3-D DDA, with uniform XY and explicit height-slab edges.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>

#ifdef _WIN32
#define WM_EXPORT extern "C" __declspec(dllexport)
#else
#define WM_EXPORT extern "C"
#endif

WM_EXPORT void wm21_trace(const double* endpoints, size_t n, const double* origin,
                         double xmin, double ymin, double step, int nx, int ny,
                         const double* zedges, int nz, const unsigned char* hits,
                         unsigned char* seen) {
    const int dims[3] = {nx, ny, nz};
    const double lo[3] = {xmin, ymin, zedges[0]};
    const double hi[3] = {xmin+step*nx, ymin+step*ny, zedges[nz]};
    const double inf = std::numeric_limits<double>::infinity();
    for (size_t ray=0; ray<n; ++ray) {
        double dir[3], inv[3], enter=0., exit=1.;
        for (int a=0; a<3; ++a) {
            dir[a] = endpoints[3*ray+a] - origin[a];
            if (dir[a]==0.) {
                inv[a] = 0.;
                if (origin[a]<lo[a] || origin[a]>=hi[a]) exit=-1.;
            } else {
                inv[a] = 1./dir[a];
                double t1=(lo[a]-origin[a])*inv[a], t2=(hi[a]-origin[a])*inv[a];
                enter = std::max(enter, std::min(t1,t2));
                exit = std::min(exit, std::max(t1,t2));
            }
        }
        if (exit-enter<=1e-12 || (dir[0]==0. && dir[1]==0. && dir[2]==0.)) continue;
        int cell[3], sign[3];
        double next[3];
        // Probe the open interval just inside the clipped entry. The final
        // bound avoids exceeding a very short clipped segment.
        double t0=enter+std::min(1e-12,0.5*(exit-enter));
        for (int a=0;a<3;++a) {
            double p=origin[a]+dir[a]*t0;
            cell[a]=(a<2) ? static_cast<int>(std::floor((p-lo[a])/step))
                          : static_cast<int>(std::upper_bound(zedges,zedges+nz+1,p)-zedges)-1;
            cell[a]=std::max(0,std::min(dims[a]-1,cell[a]));
            sign[a]=(dir[a]>0.)-(dir[a]<0.);
            int border=cell[a]+(sign[a]>0);
            next[a]=sign[a] ? (((a<2)?lo[a]+step*border:zedges[border])-origin[a])*inv[a] : inf;
        }
        while (true) {
            double leave=std::min({next[0],next[1],next[2],exit});
            if (leave-enter>1e-12) {
                size_t idx=(static_cast<size_t>(cell[0])*ny+cell[1])*nz+cell[2];
                if (hits[idx]) break;
                seen[idx]=1;
            }
            if (leave>=exit-1e-12) break;
            bool outside=false;
            for (int a=0;a<3;++a) {
                if (next[a]>leave+1e-12) continue;
                cell[a]+=sign[a];
                if (cell[a]<0 || cell[a]>=dims[a]) { outside=true; break; }
                int border=cell[a]+(sign[a]>0);
                next[a]=(((a<2)?lo[a]+step*border:zedges[border])-origin[a])*inv[a];
            }
            if (outside) break;
            enter=leave;
        }
    }
}
