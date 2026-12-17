/* Diagnostic process only. Never invoked in the policy input path. */
static int m4_ok(const Entity *a,int t) {
    return t>=0 && t<a->array_size && a->traj_valid && a->traj_valid[t] &&
           a->traj_x[t]!=INVALID_POSITION && a->traj_y[t]!=INVALID_POSITION &&
           isfinite(a->traj_x[t]) && isfinite(a->traj_y[t]);
}
/* Check the raw reference at the SAME pre-action time even if the simulated
 * entity is absent. The only output is monitor memory. */
static void m4_absent(Drive *e){
    int t=e->timestep;
    for(int j=e->active_agent_count;j<e->num_actors;++j){
        const Entity *a=e->entities+idx(e,j);
        if(!a->mark_as_expert)continue;
        mon[j][160]=1;
        if(!m4_ok(a,t))continue;
        mon[j][161]=1;
        if(a->x==a->traj_x[t] && a->y==a->traj_y[t])continue;
        mon[j][162]=1;
        mon[j][163]=(a->x==INVALID_POSITION);
        for(int i=0;i<e->active_agent_count;++i){
            const Entity *b=e->entities+idx(e,i);
            if(b->x==INVALID_POSITION || b->respawn_timestep!=-1)continue;
            float dx=a->traj_x[t]-b->x,dy=a->traj_y[t]-b->y;
            float d=dx*dx+dy*dy;
            if(d>2500.f)continue;
            if(!mon[i][148] || d<mon[i][150]){
                mon[i][150]=d;mon[i][151]=a->id;
            }
            ++mon[i][148];
            if(d<=225.f)++mon[i][149];
        }
    }
}
/* Read every source object. Reproduce the two native allocation passes
 * (32 at the count probe, actual active count at open). The temporal
 * check never passes a next-frame position to a policy or a rollout. */
__attribute__((visibility("default")))
int m4_census(const char *p,int capacity,int *out,char *name){
    Drive e={.num_agents=MAX_AGENTS,.max_controlled_agents=MAX_AGENTS,.init_steps=0,
        .init_mode=INIT_ALL_VALID,.control_mode=CONTROL_AGENTS,.episode_length=91};
    e.entities=load_map_binary(p,&e);
    if(!e.entities)return -1;
    memcpy(name,e.scenario_id,16);
    int n=e.num_objects;
    if(n<=capacity){
        set_means(&e);
        set_active_agents(&e);
        int active=e.active_agent_count;
        free(e.active_agent_indices);free(e.static_agent_indices);free(e.expert_static_agent_indices);
        e.num_agents=active;
        set_active_agents(&e);
        set_start_position(&e);
        for(int k=0;k<n;++k){
            const Entity *a=e.entities+k;
            int *r=out+20*k;
            r[0]=k;r[1]=a->id;r[2]=a->type;r[3]=a->array_size;r[4]=m4_ok(a,0);
            for(int j=0;j<e.num_actors;++j)if(idx(&e,j)==k){
                r[5]=j<e.active_agent_count?1:(a->mark_as_expert?3:2);
                r[6]=j;
            }
            r[7]=r[8]=r[9]=-1;
            /* Standalone copy. The same skip guard as c_step, calling the
             * original move_expert. No edits to the loaded trajectory. */
            Entity state=*a;
            Drive sim={.entities=&state};
            int gap=0,seen=0;
            for(int t=0;t<=90;++t){
                int ok=m4_ok(a,t);
                if(t && r[5]==3 && state.x!=INVALID_POSITION){
                    sim.timestep=t;move_expert(&sim,NULL,0);
                }
                if(!ok){
                    if(seen){
                        gap=1;
                        if(r[8]<0)r[8]=t;
                    }
                    continue;
                }
                if(!seen)r[7]=t;
                ++r[10];
                if(gap){++r[11];gap=0;if(r[9]<0)r[9]=t;}
                if(r[9]>=0){
                    ++r[12];
                    if(hypotf(a->traj_vx[t],a->traj_vy[t])>=1.f)++r[13];
                }
                if(r[5]==3){
                    int absent=state.x==INVALID_POSITION;
                    if(absent)++r[14];
                    if(r[9]>=0 && absent)++r[15];
                    if(!absent && (state.x!=a->traj_x[t] || state.y!=a->traj_y[t]))++r[16];
                }
                seen=1;
            }
            r[17]=active;r[18]=(k==e.sdc_track_index);r[19]=a->mark_as_expert;
        }
        free(e.active_agent_indices);free(e.static_agent_indices);free(e.expert_static_agent_indices);
    }
    for(int i=0;i<e.num_entities;++i)free_entity(&e.entities[i]);
    free(e.entities);free(e.tracks_to_predict_indices);
    return n;
}
/* Positive control and two structural counterexamples with the real indexer. */
__attribute__((visibility("default")))
int m4_edge_probe(int mode,float *result){
    Entity objects[4]={{0}};
    int active=0;
    float bounds_x[2]={-52,53},bounds_y[2]={-52,53};
    float edge_x[2]={-4,mode==1?44:4},edge_y[2]={0,0};
    float crowd_x[751],crowd_y[751];
    for(int j=0;j<=750;j++){crowd_x[j]=.5f*(j%2);crowd_y[j]=.2f;}
    objects[0]=(Entity){.length=4,.width=2,.type=VEHICLE,.heading_x=1,.respawn_timestep=-1,.valid=1};
    objects[1]=(Entity){.type=ROAD_LINE,.array_size=2,.traj_x=bounds_x,.traj_y=bounds_y};
    objects[2]=(Entity){.type=ROAD_LINE,.array_size=mode==2?751:1,.traj_x=crowd_x,.traj_y=crowd_y};
    objects[3]=(Entity){.type=ROAD_EDGE,.array_size=2,.traj_x=edge_x,.traj_y=edge_y};
    Drive e={.entities=objects,.num_entities=4,.num_objects=1,.num_actors=1,
        .active_agent_count=1,.active_agent_indices=&active};
    init_grid_map(&e);
    float temp[1][192]={{0}};
    mon=temp; m4_edges(&e); mon=NULL;
    memcpy(result,temp[0]+100,20*sizeof(float));
    compute_agent_metrics(&e,0);
    GridMap *g=e.grid_map;
    for(int i=0;i<g->grid_cols*g->grid_rows;i++)free(g->cells[i]);
    free(g->cells);free(g->cell_entities_count);free(g);
    return objects[0].collision_state;
}

