if(route==actual && details) {
    // Same post-motion geometry, history and event. Only velocity in this copy varies.
    Entity alt[MAX_AGENTS];
    for(int mode=0;mode<3;mode++){
        memcpy(alt,w->frame,w->frame_count*sizeof(Entity));
        for(int k=0;k<w->frame_count;k++){
            Entity *e=&alt[k];
            float *r=mon[k]+18;
            if(k==slot)continue;
            if(mode==1 && r[17]) {e->vx=r[10]; e->vy=r[11];}
            if(mode==2 && k<env->active_agent_count && !e->current_goal_reached &&
               relative_distance_2d(e->x,e->y,e->goal_position_x,e->goal_position_y)<env->goal_radius &&
               sqrtf(e->vx*e->vx+e->vy*e->vy)<=env->goal_speed){
                e->vx=e->vy=0; mon[slot][148]=1;
            }
        }
        scores=mon[slot]+99+mode*16; scores[0]=scores[13]=-1;
        flags=mode==0?mon[slot]+150:NULL;
        DDRHistory local=in;
        float out[DDR_COUNT]={0};
        ddr_compute(&view,ego,prev,life->start_distance,distance,steering,goal,
                    live->collision_state==VEHICLE_COLLISION,live->collision_state==OFFROAD,
                    &p,&local,out,alt,slot);
        scores[1]=out[DDR_lead_speed_limit_mps];
        scores[2]=out[DDR_reference_speed_mps]; scores[3]=out[DDR_risk_cost];
        scores[4]=out[DDR_p_max]; scores[5]=out[DDR_progress]; scores[6]=out[DDR_drive_reward];
        scores[7]=out[DDR_ttc_capped_s]; scores[8]=out[DDR_risk_reward]; scores[9]=out[DDR_speed_reward];
        scores[10]=out[DDR_forward_projection]; scores[11]=out[DDR_flow_alignment]; scores[12]=out[DDR_lane_found];
        flags=NULL; scores=NULL;
    }
}
