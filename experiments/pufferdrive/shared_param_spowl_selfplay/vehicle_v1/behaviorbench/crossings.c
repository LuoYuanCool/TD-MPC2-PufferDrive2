/* C implementation of BehaviorBench extract_benchmark::_segments_intersect
 * using the same strict fp32 signs. Candidate screening only. */
#include <math.h>
int count(int n, int k, const float pts[][4][91], const unsigned char valid[][91], const unsigned char* ok) {
 int num=0;
 for(int j=0;j<n;j++){
  if(k==j || !ok[j])continue;
  for(int a=0;a<90;a++){
   if(!valid[k][a]||!valid[k][a+1]) continue;
   float x=pts[k][0][a],y=pts[k][1][a],X=pts[k][0][a+1],Y=pts[k][1][a+1];
   float lx=fminf(x,X),hx=fmaxf(x,X),ly=fminf(y,Y),hy=fmaxf(y,Y);
   for(int b=0;b<90;b++){
    if(!valid[j][b]||!valid[j][b+1])continue;
    float u=pts[j][0][b],v=pts[j][1][b],U=pts[j][0][b+1],V=pts[j][1][b+1];
    if((u<lx && U<lx)||(u>hx && U>hx)||(v<ly && V<ly)||(v>hy && V>hy))continue;
    float d1=(U-u)*(y-v)-(V-v)*(x-u),d2=(U-u)*(Y-v)-(V-v)*(X-u);
    float d3=(X-x)*(v-y)-(Y-y)*(u-x),d4=(X-x)*(V-y)-(Y-y)*(U-x);
    if(((d1>0&&d2<0)||(d1<0&&d2>0))&&((d3>0&&d4<0)||(d3<0&&d4>0))){num++;goto next;}
   }
  }
  next:;
 }
 return num;
}
