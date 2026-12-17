/* Diagnostic observer. Never writes to simulator state. The single-step
 * Classic motion is evaluated on a copy to retain even the final pose. */
#include "drive.h"
#include <Python.h>
#include <float.h>
#include "pufferdrive_ddr_v1.h"
static float gap(Drive*env, Entity*a,int *hit){
    float c=cosf(a->heading),s=sinf(a->heading),L=a->length*.5f,W=a->width*.5f;
    float v[4][2],best=INFINITY;
    for(int k=0;k<4;k++){
        v[k][0]=a->x+(offsets[k][0]*L*c-offsets[k][1]*W*s);
        v[k][1]=a->y+(offsets[k][0]*L*s+offsets[k][1]*W*c);
    }
    GridMapEntity nb[MAX_ENTITIES_PER_CELL*25];
    int n=checkNeighbors(env,a->x,a->y,nb,MAX_ENTITIES_PER_CELL*25,collision_offsets,25);
    for(int j=0;j<n;j++){
        if(nb[j].entity_idx<0)continue;
        Entity*e=env->entities+nb[j].entity_idx;
        if(e->type!=ROAD_EDGE)continue;
        int m=nb[j].geometry_idx;
        float p[]={e->traj_x[m],e->traj_y[m]}, q[]={e->traj_x[m+1],e->traj_y[m+1]};
        for(int k=0;k<4;k++){
            float *x=v[k],*y=v[(k+1)%4];
            if(check_line_intersection(x,y,p,q)){*hit=1;return 0;}
            if(hit[1])continue;
            best=fminf(best,point_to_segment_distance_2d(x[0],x[1],p[0],p[1],q[0],q[1]));
            best=fminf(best,point_to_segment_distance_2d(p[0],p[1],x[0],x[1],y[0],y[1]));
            best=fminf(best,point_to_segment_distance_2d(q[0],q[1],x[0],x[1],y[0],y[1]));
        }
    }
    return isfinite(best)?best:NAN;
}
__attribute__((visibility("default"))) void measure(Drive**ptrs,int n,int cap,DDRParams*params,float *actions,float*out){
    DDRParams p=*params;p.free_speed_mps=1e5f;
    for(int i=0;i<n;i++){
        Drive*e=ptrs[i];
        for(int j=0;j<e->active_agent_count;j++){
            int id=e->active_agent_indices[j],count=0;
            Entity a=e->entities[id];
            float *v=out+7*(i*cap+j);
            v[0]=hypotf(a.vx,a.vy);
            int flag[2]={0};v[1]=gap(e,&a,flag);
            DDRLane lane=ddr_match_lane(e,&a,&p,-1);
            float speed=ddr_curve_speed(e,&lane,&p);
            v[2]=speed>=p.free_speed_mps?0:p.comfort_lateral_accel_mps2/(speed*speed);
            for(int k=0;k<e->num_actors;k++){
                int idx=k<e->active_agent_count?e->active_agent_indices[k]:e->static_agent_indices[k-e->active_agent_count];
                Entity *b=e->entities+idx;
                if(idx!=id && b->valid && !b->removed && b->respawn_timestep==-1 && hypotf(a.x-b->x,a.y-b->y)<=15)count++;
            }
            v[3]=count;
            float h=a.heading;
            Drive tmp=*e;tmp.entities=&a;tmp.actions=actions+2*(i*cap+j);
            move_dynamics(&tmp,0,0);
            v[4]=a.heading-h;
            flag[0]=0;flag[1]=1;gap(e,&a,flag);v[5]=flag[0];
            v[6]=hypotf(a.vx,a.vy);
        }
    }
}
