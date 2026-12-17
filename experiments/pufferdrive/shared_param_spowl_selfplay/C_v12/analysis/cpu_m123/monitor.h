// A separate copy of C_v12's observer, never installed in the training process.
// Lane-local record layout [32,192]. Entity order = controlled then static list.
typedef float (*Lane)[192];
static _Thread_local Lane mon;
static _Thread_local float *scores,*flags;
static Lane buffers;
static int details;
__attribute__((visibility("default"))) void bind_records(float *buf, int deep) {
    buffers=(Lane)buf; details=deep;
}
static int idx(Drive *e,int j) {
    return j<e->active_agent_count?e->active_agent_indices[j]:e->static_agent_indices[j-e->active_agent_count];
}
static void record_entities(Drive *e, int offset) {
    int t=e->timestep;
    for (int j=0;j<e->num_actors;j++){
        Entity *a=&e->entities[idx(e,j)];
        float *v=mon[j]+offset;
        int controlled=j<e->active_agent_count, replay=!controlled && a->mark_as_expert;
        int valid=a->x!=INVALID_POSITION && !a->removed && a->respawn_timestep==-1;
        v[0]=controlled?1:replay?3:2;
        v[1]=a->id; v[2]=a->type; v[3]=a->x; v[4]=a->y;
        v[5]=a->heading_x; v[6]=a->heading_y; v[7]=a->vx; v[8]=a->vy;
        v[9]=valid; v[10]=a->vx; v[11]=a->vy;
        v[12]=v[13]=NAN; v[14]=0; v[15]=a->respawn_count; v[16]=t;
        if(replay) {
            int ok=valid && t<a->array_size && a->traj_valid[t] && a->traj_x[t]==a->x && a->traj_y[t]==a->y;
            v[9]=ok; v[10]=v[11]=NAN;
            if(!ok) { v[14]=1; continue; }
            v[10]=a->traj_vx[t]; v[11]=a->traj_vy[t];
            if(t==0 || !a->traj_valid[t-1] || a->traj_x[t-1]==INVALID_POSITION) v[14]=2;
            else {
                float dx=(a->x-a->traj_x[t-1])/e->dt,dy=(a->y-a->traj_y[t-1])/e->dt;
                if(hypotf(dx,dy)>100) {v[14]=3; v[10]=v[11]=NAN; v[9]=0; continue;}
                v[12]=dx; v[13]=dy;
                if(!isfinite(v[10]) || !isfinite(v[11])) {v[10]=dx; v[11]=dy; v[14]=4;}
            }
            v[17]=hypotf(v[10],v[11])>=1 && hypotf(v[7],v[8])<=.05f;
        }
    }
    if(offset!=0)return;
    for(int i=0;i<e->active_agent_count;i++){
        Entity *a=&e->entities[idx(e,i)];
        int slot=0;
        for(int j=0;j<e->num_actors;j++){
            Entity *b=&e->entities[idx(e,j)];
            if(b->type>3)break;
            if(j==i || a->respawn_timestep!=-1 || b->respawn_timestep!=-1)continue;
            float dx=b->x-a->x, dy=b->y-a->y;
            if(dx*dx+dy*dy<=2500.f)mon[i][36+slot++]=j+1;
        }
    }
}
// Called only within an accepted native contact, before collision handling.
static void all_contacts(Drive *e,int agent_idx,int first) {
    if(!mon || !details)return;
    int k=0;
    while(k<e->active_agent_count && idx(e,k)!=agent_idx)++k;
    if(k==e->active_agent_count)return;
    Entity *a=&e->entities[agent_idx];
    for(int j=0;j<e->num_actors;j++){
        Entity *b=&e->entities[idx(e,j)];
        if(k==j || b->respawn_timestep!=-1)continue;
        float dx=b->x-a->x,dy=b->y-a->y;
        if(dx*dx+dy*dy<=225.f && check_aabb_collision(a,b))
            mon[k][67+j]=(idx(e,j)==first?2:1);
    }
}
