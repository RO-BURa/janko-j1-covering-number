// Andrade-Resende-Werneck iterated local search for MIS (simplified)
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
int n,m,*deg,**adj; int *inS,*tight,*sol,solsz,*best,bestsz;
unsigned long long rs=88172645463325252ULL; unsigned rnd(){rs^=rs<<13;rs^=rs>>7;rs^=rs<<17;return (unsigned)rs;}
int *pos,*fre,nfree; // free vertices: not in S, tight==0
void addfree(int v){pos[v]=nfree;fre[nfree++]=v;}
void delfree(int v){int p=pos[v];int u=fre[--nfree];fre[p]=u;pos[u]=p;pos[v]=-1;}
void ins(int v){inS[v]=1;solsz++; if(pos[v]>=0)delfree(v); for(int i=0;i<deg[v];i++){int u=adj[v][i]; if(tight[u]==0&&pos[u]>=0)delfree(u); tight[u]++;}}
void rem(int v){inS[v]=0;solsz--; for(int i=0;i<deg[v];i++){int u=adj[v][i]; tight[u]--; if(tight[u]==0&&!inS[u])addfree(u);} if(tight[v]==0)addfree(v);}
int fill(){int c=0; while(nfree){int v=fre[rnd()%nfree]; ins(v);c++;} return c;}
// two-improvement: remove x in S, insert two non-adjacent 1-tight neighbors
int twoimp(){
  int *order=malloc(n*sizeof(int)),k=0; for(int v=0;v<n;v++) if(inS[v]) order[k++]=v;
  for(int i=k-1;i>0;i--){int j=rnd()%(i+1);int t=order[i];order[i]=order[j];order[j]=t;}
  for(int a=0;a<k;a++){int x=order[a]; int L[64],nl=0;
    for(int i=0;i<deg[x];i++){int u=adj[x][i]; if(tight[u]==1) L[nl++]=u;}
    if(nl<2) continue;
    for(int i=0;i<nl;i++)for(int j=i+1;j<nl;j++){int u=L[i],w=L[j],ok=1; for(int t=0;t<deg[u];t++) if(adj[u][t]==w){ok=0;break;}
      if(ok){rem(x);ins(u);ins(w);fill();free(order);return 1;}}
  }
  free(order); return 0;}
int main(int argc,char**argv){
  FILE*f=fopen(argv[1],"r"); long iters=atol(argv[2]); rs^=atol(argv[3])*2654435761ULL;
  fscanf(f,"%d %d",&n,&m); int *ea=malloc(m*sizeof(int)),*eb=malloc(m*sizeof(int)); deg=calloc(n,sizeof(int));
  for(int i=0;i<m;i++){fscanf(f,"%d %d",&ea[i],&eb[i]);deg[ea[i]]++;deg[eb[i]]++;}
  adj=malloc(n*sizeof(int*)); int*c=calloc(n,sizeof(int)); for(int v=0;v<n;v++)adj[v]=malloc(deg[v]*sizeof(int));
  for(int i=0;i<m;i++){adj[ea[i]][c[ea[i]]++]=eb[i];adj[eb[i]][c[eb[i]]++]=ea[i];}
  inS=calloc(n,4);tight=calloc(n,4);pos=malloc(n*4);fre=malloc(n*4);best=calloc(n,4);sol=calloc(n,4);
  for(int v=0;v<n;v++){pos[v]=-1;} nfree=0; for(int v=0;v<n;v++)addfree(v);
  fill(); while(twoimp()); bestsz=solsz; memcpy(best,inS,n*4);
  int *saveS=malloc(n*4); int savesz;
  for(long it=0;it<iters;it++){
    memcpy(saveS,inS,n*4); savesz=solsz;
    // perturb: force-insert k random non-solution vertices
    int k=1; if(rnd()%(2*solsz+1)==0) k=1+rnd()%4;
    for(int t=0;t<k;t++){int v; do v=rnd()%n; while(inS[v]); for(int i=0;i<deg[v];i++) if(inS[adj[v][i]]) rem(adj[v][i]); ins(v);}
    fill(); while(twoimp());
    if(solsz>bestsz){bestsz=solsz;memcpy(best,inS,n*4);fprintf(stderr,"it %ld best %d\n",it,bestsz);}
    else if(solsz<savesz && rnd()%(1+ (savesz-solsz)*(savesz-solsz)*4)!=0){ // revert
      for(int v=0;v<n;v++) if(inS[v]) rem(v);
      for(int v=0;v<n;v++) if(saveS[v]) ins(v);
    }
  }
  printf("%d\n",bestsz); for(int v=0;v<n;v++) if(best[v]) printf("%d ",v); printf("\n");
}
