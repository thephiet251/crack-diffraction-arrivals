#include <stdio.h>
#include <math.h>
#include <stdlib.h>
#define T 1e-8
int n,m,ra[64],rt[64],rb[64];int REQ,NP,NF,NK;double RQ;double rc[64],P[12][2],(*Q)[2];
static double D(double*a,double*b){return hypot(a[0]-b[0],a[1]-b[1]);}
static int best; static int c1[14][12]; static int ok2[64][12][12]; static int nt,ti[64];
static void rec(int b,int*as,int s){ if(b==NF){if(s>best)best=s;return;}
 int rem=0;for(int k=b;k<NF;k++){int x=0;for(int p=0;p<NP;p++)if(c1[k][p]>x)x=c1[k][p];rem+=x;}
 for(int j=0;j<nt;j++){int i=ti[j];if((ra[i]>=b||rb[i]>=b))rem++;} if(s+rem<=best||s+rem<REQ)return;
 for(int p=0;p<NP;p++){as[b]=p;int t=s+c1[b][p];for(int j=0;j<nt;j++){int i=ti[j],o=-1;if(ra[i]==b&&rb[i]<b)o=rb[i];else if(rb[i]==b&&ra[i]<b)o=ra[i];if(o>=0)t+=ok2[i][p][as[o]];}rec(b+1,as,t);} }
static int score(double*X,double*Y){double d[12][12];if(!X){NP=NK;}else{P[NK][0]=X[0];P[NK][1]=X[1];if(Y){P[NK+1][0]=Y[0];P[NK+1][1]=Y[1];NP=NK+2;}else NP=NK+1;}
 for(int i=0;i<NP;i++)for(int j=0;j<NP;j++)d[i][j]=D(P[i],P[j]);
 for(int b=0;b<NF;b++)for(int p=0;p<NP;p++)c1[b][p]=0; nt=0;int ub=0;
 for(int i=0;i<m;i++){ if(!rt[i]){for(int p=0;p<NP;p++)c1[ra[i]][p]+=fabs(d[p][rb[i]]-rc[i])<T;}
  else{int any=0;for(int p=0;p<NP;p++)for(int q=0;q<NP;q++)any|=(ok2[i][p][q]=fabs(d[p][q]-rc[i])<T); if(any){ti[nt++]=i;ub++;}}}
 for(int b=0;b<NF;b++){int x=0;for(int p=0;p<NP;p++)if(c1[b][p]>x)x=c1[b][p];ub+=x;}
 if(ub<REQ)return 0; best=0;int as[14];rec(0,as,0);return best;}
int main(int ac,char**av){FILE*f=fopen(av[1],"r");int nu;fscanf(f,"%d %d %d %d %d %d",&n,&m,&NK,&NF,&nu,&REQ);for(int i=0;i<NK;i++)fscanf(f,"%lf %lf",&P[i][0],&P[i][1]);
 for(int i=0;i<m;i++)fscanf(f,"%d %d %d %lf",ra+i,rt+i,rb+i,rc+i);Q=malloc(16*n);for(int i=0;i<n;i++)fscanf(f,"%lf %lf",&Q[i][0],&Q[i][1]);
 long c=0,h=0;int mx=0;if(nu==0){int R=REQ;REQ=R;int s=score(0,0);printf("s1 %d\nbest0 %d\n",0,s);return 0;}{int R=REQ;REQ=1;int s1=0;for(int i=0;i<n;i++){int s=score(Q[i],0);if(s>s1)s1=s;if(nu==1&&s>=R)printf("hit %d %.9f %.9f %.9f %.9f\n",s,Q[i][0],Q[i][1],Q[i][0],Q[i][1]);}printf("s1 %d\n",s1);REQ=R;if(nu==1)return 0;}
 // most records one new point realizes to P: single point, Y=X far away
 for(int i=0;i<n;i++)for(int j=i;j<n;j++){c++;int s=score(Q[i],Q[j]);if(s>mx)mx=s;if(s>=REQ){h++;printf("hit %d %.9f %.9f %.9f %.9f\n",s,Q[i][0],Q[i][1],Q[j][0],Q[j][1]);}}
 printf("family 1: %ld pairs, hits %ld\n",c,h);
 double L[64];int nl=0;for(int i=0;i<m;i++){int d=0;for(int j=0;j<nl;j++)d|=fabs(L[j]-rc[i])<T;if(!d)L[nl++]=rc[i];}
 c=0;h=0;for(int i=0;i<n;i++)for(int k=0;k<NK;k++)for(int a=0;a<nl;a++)for(int b=0;b<nl;b++){double r=L[a],s=L[b],d=D(P[k],Q[i]);if(d<1e-9||d>r+s||d<fabs(r-s))continue;
  double A=(r*r-s*s+d*d)/2/d,H=sqrt(fmax(r*r-A*A,0)),ex=(Q[i][0]-P[k][0])/d,ey=(Q[i][1]-P[k][1])/d;
  for(int g=-1;g<2;g+=2){double Y[2]={P[k][0]+A*ex-g*H*ey,P[k][1]+A*ey+g*H*ex};if(Y[0]<=0||Y[0]>=6||Y[1]<=0||Y[1]>=6)continue;c++;int t=score(Q[i],Y);if(t>=REQ){h++;printf("hit %d %.9f %.9f %.9f %.9f\n",t,Q[i][0],Q[i][1],Y[0],Y[1]);}}}
 printf("family 2: %ld, hits %ld, lengths %d\n",c,h,nl);}
