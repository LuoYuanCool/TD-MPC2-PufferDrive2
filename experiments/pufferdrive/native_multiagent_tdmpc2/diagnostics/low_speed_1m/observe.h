/* These independent diagnostic hooks only read native physics state. */
enum {OBS_FIELDS=21};
static float *observations_out;
static _Thread_local float *records;
static _Thread_local int target_index;
static void measure_before(Drive *env){
    for(int i=0;i<env->active_agent_count;i++){
        Entity *a=&env->entities[env->active_agent_indices[i]];
        float *v=records+i*OBS_FIELDS;
        v[0]=a->vx; v[1]=a->vy; v[2]=a->heading; v[3]=a->x; v[4]=a->y;
        v[5]=a->type; v[6]=a->respawn_timestep; v[7]=a->stopped;
        if(i!=target_index) continue;
        float front=1000.f,near=1000.f,front_v=0.f,closing=0.f;
        for(int j=0;j<env->num_actors;j++){
            int idx=j<env->active_agent_count ? env->active_agent_indices[j] : env->static_agent_indices[j-env->active_agent_count];
            Entity *b=&env->entities[idx];
            if(b==a || b->type>3 || b->removed || b->x==INVALID_POSITION || fabsf(b->z-a->z)>3.0f)continue;
            float dx=b->x-a->x,dy=b->y-a->y,d=hypotf(dx,dy);
            float relx=dx*a->heading_x+dy*a->heading_y, rely=-dx*a->heading_y+dy*a->heading_x;
            if(d<near){ near=d; closing=-(dx*(b->vx-a->vx)+dy*(b->vy-a->vy))/fmaxf(d,0.001f); }
            if(relx>0 && fabsf(rely)<(a->width+b->width)*0.5f+0.5f){
                float projected=0.5f*(fabsf(cosf(b->heading-a->heading))*b->length+fabsf(sinf(b->heading-a->heading))*b->width);
                float gap=relx-a->length*0.5f-projected;
                if(gap<front){front=gap;front_v=b->vx*a->heading_x+b->vy*a->heading_y;}
            }
        }
        v[8]=front;v[9]=front_v;v[10]=near;v[11]=closing;
    }
}
static void measure_motion(Drive *env){
    for(int i=0;i<env->active_agent_count;i++){
        Entity *a=&env->entities[env->active_agent_indices[i]];
        float *v=records+i*OBS_FIELDS;
        v[12]=a->vx;v[13]=a->vy;v[14]=a->heading;v[15]=a->x;v[16]=a->y;
    }
}
static void measure_events(Drive *env){
    for(int i=0;i<env->active_agent_count;i++){
        Entity *a=&env->entities[env->active_agent_indices[i]];
        float *v=records+i*OBS_FIELDS;
        v[17]=a->collision_state;v[18]=a->metrics_array[REACHED_GOAL_IDX];v[19]=a->stopped;v[20]=env->rewards[i];
    }
}
