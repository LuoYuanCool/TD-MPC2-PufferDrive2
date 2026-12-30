// SPDX-License-Identifier: AGPL-3.0
// Read only. Same Drive definitions as the upstream extension. No stepping, scoring or inference.
#include "drive.h"
typedef struct {Drive **envs; int num_envs;} SingleVec;
__attribute__((visibility("default")))
int read_live(SingleVec *vec,float (*rows)[13],int n,int *indices,int m) {
    if (!vec || vec->num_envs!=1 || !vec->envs[0]) return -1;
    const Drive *d=vec->envs[0];
    if (n<d->num_objects || m<d->active_agent_count) return -2;
    for (int i=0; i<d->active_agent_count; ++i) indices[i]=d->active_agent_indices[i];
    for (int i=0;i<d->num_objects;i++){
        const Entity *e=d->entities+i;
        float *a=rows[i];
        a[0]=e->x; a[1]=e->y; a[2]=e->vx; a[3]=e->vy; a[4]=e->heading;
        a[5]=e->width; a[6]=e->length; a[7]=e->collision_state; a[8]=e->collided_with_index;
        a[9]=e->collision_x; a[10]=e->collision_y;
        a[11]=e->collision_other_x; a[12]=e->collision_other_y;
    }
    return d->num_objects;
}
