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
        // Diagnostic only. No velocity is assigned to an entity.
        int band=0;
        mon[j][165]=mon[j][166]=NAN;
        if(m4_ok(a,t-1)){
            float vx=(a->traj_x[t]-a->traj_x[t-1])/e->dt;
            float vy=(a->traj_y[t]-a->traj_y[t-1])/e->dt;
            float speed=sqrtf(vx*vx+vy*vy);
            if(isfinite(speed) && hypotf(vx,vy)<=100.f){
                band=(speed==0.f)?1:(speed<1.f?2:3);
                mon[j][165]=speed;
                mon[j][166]=hypotf(vx-a->traj_vx[t],vy-a->traj_vy[t]);
            }
        }
        mon[j][164]=band;
        Entity expected=*a;
        Drive isolated={.entities=&expected,.timestep=t};
        move_expert(&isolated,NULL,0);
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
            ++mon[i][152+band];
            if(d<=225.f){
                ++mon[i][149];
                if(b->type!=PEDESTRIAN && expected.respawn_timestep==-1){
                    Entity probe=*b;
                    if(check_aabb_collision(&probe,&expected)){
                        if(!mon[i][156])mon[i][157]=a->id;
                        ++mon[i][156];
                    }
                }
            }
            mon[i][158]=b->x;mon[i][159]=b->y;
        }
    }
}

