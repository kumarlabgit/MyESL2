#include <stdio.h>
#include <math.h>
#include <string.h>
#include <stdint.h>
#include "overlapping_workspace.hpp"

// One group of G: entries start..end (0-based, inclusive) and the group's
// weight. The bounds are integers because a float cannot hold every index
// past 2^24.
struct OverlapGroup {
    int32_t start, end;
    float weight;
};


/*
 * -------------------------------------------------------------------
 *                       Function and parameter
 * -------------------------------------------------------------------
 *
 * In this file, we focus solving the following problem
 *
 * 1/2 \|x-v\|^2 + \lambda_1 \|x\|_1 + \lambda_2 \sum w_i \|x_{G_i}\|,
 *
 * where x and v are of dimension p,
 *       w >0, and G_i contains the indices for the i-th group
 *
 * The file is implemented in the following in Matlab:
 *
 * x=overlapping(v, p, g, lambda1, lambda2, w, G, Y, maxIter, flag, tol, ws);
 *
 * x and v are vectors of dimension p
 *
 * g denotes the number of groups
 *
 * lambda1 and labmda2 are non-negative regularization paramter
 *
 * G is a vector containing the indices for the groups
 * G_1, G_2, ..., G_g
 *
 * w is an array of g OverlapGroup
 * w[i].start contains the starting index of the i-th group in G
 * w[i].end   contains the ending index   of the i-th group in G
 * w[i].weight contains the weight for the i-th group
 *
 * Y is the dual of \|x_{G_i}\|, it is of the same size as G
 *
 * maxIter is the maximal number of iteration
 *
 * flag=0, we apply the pure projected gradient descent
 *      (forward and backward line search is used)
 *
 * flag=1, we apply the projected gradient descent with restart
 *
 * in the future, we may apply the accelerated gradient descent
 *  with adaptive line search (see our KDD'09 paper) with other "flag"
 *
 *
 * Note:
 *
 *  1. One should ensure w[i].end-w[i].start+1=|G_i|.
 *      !! The program does not check w[i].end-w[i].start+1=|G_i|.!!
 *
 *  2. The index in G and w starts from 0
 *
 * -------------------------------------------------------------------
 *                       History:
 * -------------------------------------------------------------------
 *
 * Composed by Jun Liu on May 17, 2010
 *
 * For any question or suggestion, please email j.liu@asu.edu or
 *                                              jun.liu.80@gmail.com
 *
 */


/*
 * --------------------------------------------------------------------
 *              Identifying some zero Entries
 * --------------------------------------------------------------------
 *
 * lambda1, lambda2 should be non-negative
 *
 * v is the vector of size p to be projected
 *
 *
 * zeroGroupFlag is a vector of size g
 *
 * zeroGroupFlag[i]=0 denotes that the corresponding group is definitely zero
 * zeroGroupFlag[i]=1 denotes that the corresponding group is (possibly) nonzero
 *
 *
 * u is a vector of size p
 *
 *
 * entrySignFlag is a vector of size p
 *
 * entrySignFlag[i]=0 denotes that the corresponding entry is definitely zero
 * entrySignFlag[i]=1 denotes that the corresponding entry is (possibly) positive
 * entrySignFlag[i]=-1 denotes that the corresponding entry is (possibly) negative
 *
 */

inline void identifySomeZeroEntries(float * u, int * zeroGroupFlag, int *entrySignFlag,
        int *pp, int *gg,
        float *v, float lambda1, float lambda2,
        int p, int g, const OverlapGroup *w, const int32_t *G){

    int i, j, newZeroNum, iterStep=0;
    float twoNorm, temp;

    /*
     * process the L1 norm
     *
     * generate the u>=0, and assign values to entrySignFlag
     *
     */
    for(i=0;i<p;i++){
        if (v[i]> lambda1){
            u[i]=v[i]-lambda1;

            entrySignFlag[i]=1;
        }
        else{
            if (v[i] < -lambda1){
                u[i]= -v[i] -lambda1;

                entrySignFlag[i]=-1;
            }
            else{
                u[i]=0;

                entrySignFlag[i]=0;
            }
        }
    }

    /*
     * Applying Algorithm 1 for identifying some sparse groups
     *
     */

    /* zeroGroupFlag denotes whether the corresponding group is zero */
    for(i=0;i<g;i++)
        zeroGroupFlag[i]=1;

    while(1){

        iterStep++;

        if (iterStep>g+1){

           printf("\n Identify Zero Group: iterStep= %d. The code might have a bug! Check it!", iterStep);
           return;
        }

        /*record the number of newly detected sparse groups*/
        newZeroNum=0;

        for (i=0;i<g;i++){

            if(zeroGroupFlag[i]){

                /*compute the two norm of the */

                twoNorm=0;
                for(j=w[i].start ; j<= w[i].end; j++){
                    temp=u[ (int) G[j]];
                    twoNorm+=temp*temp;
                }
                twoNorm=sqrt(twoNorm);

                /*
                printf("\n twoNorm=%2.5f, %2.5f",twoNorm,lambda2 * w[i].weight);
                */

                /*
                 * Test whether this group should be sparse
                 */
                if (twoNorm<= lambda2 * w[i].weight ){
                    zeroGroupFlag[i]=0;

                    for(j=w[i].start ; j<= w[i].end; j++)
                        u[ (int) G[j]]=0;

                    newZeroNum++;

                    /*
                    printf("\n zero group=%d", i);
                     */
                }
            } /*end of if(!zeroGroupFlag[i]) */

        } /*end of for*/

        if (newZeroNum==0)
            break;
    }

    *pp=0;
    /* zeroGroupFlag denotes whether the corresponding entry is zero */
    for(i=0;i<p;i++){
        if (u[i]==0){
            entrySignFlag[i]=0;
            *pp=*pp+1;
        }
    }

    *gg=0;
    for(i=0;i<g;i++){
        if (zeroGroupFlag[i]==0)
            *gg=*gg+1;
    }
}



/*
 *
 * function: xFromY
 *
 * compute x=max(u-Y * e, 0);
 *
 * xFromY(x, y, u, Y, p, g, zeroGroupFlag, G, w);
 *
 * y=u-Y * e - max( u - Y * e, 0)
 *
 */

inline void xFromY(float *x, float *y,
        float *u, float *Y,
        int p, int g, int *zeroGroupFlag,
        const int32_t *G, const OverlapGroup *w){

    int i,j;


    for(i=0;i<p;i++)
        x[i]=u[i];

    for(i=0;i<g;i++){
        if(zeroGroupFlag[i]){ /*this group is non-zero*/

            for(j=w[i].start ; j<= w[i].end; j++){
                x[ (int) G[j] ] -= Y[j];
            }
        }
    }/*end of for(i=0;i<g;i++) */

    for(i=0;i<p;i++){
        if (x[i]>=0){
            y[i]=0;
        }
        else{
            y[i]=x[i];
            x[i]=0;
        }
    }
}

/*
 *
 * function: YFromx
 *
 * compute Y=subgradient(x)
 *
 * YFromx(Y, xnew, Ynew, lambda2, g, zeroGroupFlag, G, w);
 *
 * The idea is that, if x_{G_i} is nonzero,
 *           we compute Y^i as x_{G_i}/ \|x_{G_i}\| * lambda2 * w[i].weight
 *                   otherwise
 *                      Y^i=Ynew^i
 *
 */


inline void YFromx(float *Y,
        float *xnew, float *Ynew,
        float lambda2, int g, int *zeroGroupFlag,
        const int32_t *G, const OverlapGroup *w){

    int i, j;
    float twoNorm, temp;

    for(i=0;i<g;i++){
        if(zeroGroupFlag[i]){ /*this group is non-zero*/

            twoNorm=0;
            for(j=w[i].start ; j<= w[i].end; j++){
                temp=xnew[ (int) G[j] ];

                Y[j]=temp;

                twoNorm+=temp*temp;
            }
            twoNorm=sqrt(twoNorm); /* two norm for x_{G_i}*/

            if (twoNorm > 0 ){ /*if x_{G_i} is non-zero*/
                temp=lambda2 * w[i].weight / twoNorm;

                for(j=w[i].start ; j<= w[i].end; j++)
                    Y[j] *= temp;
            }
            else  /*if x_{G_j} =0, we let Y^i=Ynew^i*/
            {
                for(j=w[i].start ; j<= w[i].end; j++)
                    Y[j]=Ynew[j];
            }
        }
    }/*end of for(i=0;i<g;i++) */
}



/*
 * function: dualityGap
 *
 * compute the duality gap for the approximate solution (x, Y)
 *
 * Meanwhile, we compute
 *
 *       penalty2=\sum_{i=1}^g w_i \|x_{G_i}\|
 *
 */


inline void dualityGap(float *gap, float *penalty2,
        float *x, float *Y, int g, int *zeroGroupFlag,
        const int32_t *G, const OverlapGroup *w, float lambda2){

    int i,j;
    float temp, twoNorm, innerProduct;


    *penalty2=0;
    *gap=0;

    for(i=0;i<g;i++){
        if(zeroGroupFlag[i]){ /*this group is non-zero*/

            twoNorm=0;innerProduct=0;

            for(j=w[i].start ; j<= w[i].end; j++){
                temp=x[ (int) G[j] ];

                twoNorm+=temp*temp;

                innerProduct+=temp * Y[j];
            }

            twoNorm=sqrt(twoNorm)* w[i].weight;

            *penalty2+=twoNorm;

            twoNorm=lambda2 * twoNorm;
            if (twoNorm > innerProduct)
				*gap+=twoNorm-innerProduct;
        }
    }/*end of for(i=0;i<g;i++) */
}




/*
 * we solve the proximal opeartor:
 *
 * 1/2 \|x-v\|^2 + \lambda_1 \|x\|_1 + \lambda_2 \sum w_i \|x_{G_i}\|
 *
 * See the description of the variables in the beginning of this file
 *
 * x is the primal variable, each of its entry is non-negative
 *
 * Y is the dual variable, each of its entry should be non-negative
 *
 * flag =0: no restart
 * flag =1; restart
 *
 * tol: the precision parameter
 *
 * The following code apply the projected gradient descent method
 *
 */

// The body of overlapping_gd(), on scratch buffers that alias nothing else
// (as fresh malloc()s did): without __restrict the compiler must assume
// they might, and an olsg solve ran ~6% slower.
inline void overlapping_gd_body(float *x, float *gap, float *penalty2,
        float *v, int p, int g, float lambda1, float lambda2,
        const OverlapGroup *w, const int32_t *G, float *Y, int maxIter, int flag, float tol,
        int YSize, float *__restrict u, float *__restrict y, float *__restrict xnew, float *__restrict Ynew, int *__restrict zeroGroupFlag, int *__restrict entrySignFlag){
    int pp, gg;
    int i, j, iterStep;
    float twoNorm,temp, L=1, leftValue, rightValue, gapR, penalty2R;
    int nextRestartStep=0;

    /*
     * call the function to identify some zero entries
     *
     * entrySignFlag[i]=0 denotes that the corresponding entry is definitely zero
     *
     * zeroGroupFlag[i]=0 denotes that the corresponding group is definitely zero
     *
     */

    identifySomeZeroEntries(u, zeroGroupFlag, entrySignFlag,
        &pp, &gg,
        v, lambda1, lambda2,
        p, g, w, G);

    penalty2[1]=pp;
    penalty2[2]=gg;
    /*store pp and gg to penalty2[1] and penalty2[2]*/


    /*
     *-------------------
     *  Process Y
     *-------------------
     * We make sure that Y is feasible
     *    and if x_i=0, then set Y_{ij}=0
     */
    for(i=0;i<g;i++){

        if(zeroGroupFlag[i]){ /*this group is non-zero*/

                /*compute the two norm of the group*/
                twoNorm=0;

                for(j=w[i].start ; j<= w[i].end; j++){

                    if (! u[ (int) G[j] ] )
                        Y[j]=0;

                    twoNorm+=Y[j]*Y[j];
                }
                twoNorm=sqrt(twoNorm);

                if (twoNorm > lambda2 * w[i].weight ){
                    temp=lambda2 * w[i].weight / twoNorm;

                    for(j=w[i].start ; j<= w[i].end; j++)
                        Y[j]*=temp;
                }
        }
        else{ /*this group is zero*/
            for(j=w[i].start ; j<= w[i].end; j++)
                Y[j]=0;
        }
    }

    /*
     * set Ynew to zero
     *
     * in the following processing, we only operator Y and Ynew in the
     * possibly non-zero groups by "if(zeroGroupFlag[i])"
     *
     */
    for(i=0;i<YSize;i++)
        Ynew[i]=0;

    /*
     * ------------------------------------
     * Gradient Descent begins here
     * ------------------------------------
     */

    /*
     * compute x=max(u-Y * e, 0);
     *
     */
    xFromY(x, y, u, Y, p, g, zeroGroupFlag, G, w);


    /*the main loop */

    for(iterStep=0;iterStep<maxIter;iterStep++){


        /*
         * the gradient at Y is
         *
         *   omega'(Y)=-x e^T
         *
         *  where  x=max(u-Y * e, 0);
         *
         */


        /*
         * line search to find Ynew with appropriate L
         */

        while (1){
            /*
             * compute
             * Ynew = proj ( Y + x e^T / L )
             */
            for(i=0;i<g;i++){
                if(zeroGroupFlag[i]){ /*this group is non-zero*/

                    twoNorm=0;
                    for(j=w[i].start ; j<= w[i].end; j++){
                        Ynew[j]= Y[j] + x[ (int) G[j] ] / L;

                        twoNorm+=Ynew[j]*Ynew[j];
                    }
                    twoNorm=sqrt(twoNorm);

                    if (twoNorm > lambda2 * w[i].weight ){
                        temp=lambda2 * w[i].weight / twoNorm;

                        for(j=w[i].start ; j<= w[i].end; j++)
                            Ynew[j]*=temp;
                    }
                }
            }/*end of for(i=0;i<g;i++) */

            /*
             * compute xnew=max(u-Ynew * e, 0);
             *
             *void xFromY(float *x, float *y,
             *            float *u, float *Y,
             *            int p, int g, int *zeroGroupFlag,
             *            const int32_t *G, const OverlapGroup *w)
             */
            xFromY(xnew, y, u, Ynew, p, g, zeroGroupFlag, G, w);

            /* test whether L is appropriate*/
            leftValue=0;
            for(i=0;i<p;i++){
                if (entrySignFlag[i]){
                    temp=xnew[i]-x[i];

                    leftValue+= temp * ( 0.5 * temp + y[i]);
                }
            }

            rightValue=0;
            for(i=0;i<g;i++){
                if(zeroGroupFlag[i]){ /*this group is non-zero*/

                    for(j=w[i].start ; j<= w[i].end; j++){
                        temp=Ynew[j]-Y[j];

                        rightValue+=temp * temp;
                    }
                }
            }/*end of for(i=0;i<g;i++) */
            rightValue=rightValue/2;

            if ( leftValue <= L * rightValue){

                temp= L * rightValue / leftValue;

                if (temp >5)
                    L=L*0.8;

                break;
            }
            else{
                temp=leftValue / rightValue;

                if (L*2 <= temp)
                    L=temp;
                else
                    L=2*L;


                if ( L / g - 2* g ){

                    if (rightValue < 1e-16){
                        break;
                    }
                    else{

                        printf("\n GD: leftValue=%e, rightValue=%e, ratio=%e", leftValue, rightValue, temp);

                        printf("\n L=%e > 2 * %d * %d. There might be a bug here. Otherwise, it is due to numerical issue.", L, g, g);

                        break;
                    }
                }
            }
        }

        /* compute the duality gap at (xnew, Ynew)
         *
         * void dualityGap(float *gap, float *penalty2,
         *               float *x, float *Y, int g, int *zeroGroupFlag,
         *               const int32_t *G, const OverlapGroup *w, float lambda2)
         *
         */
        dualityGap(gap, penalty2, xnew, Ynew, g, zeroGroupFlag, G, w, lambda2);

        /*
         * flag =1 means restart
         *
         * flag =0 means with restart
         *
         * nextRestartStep denotes the next "step number" for
         *            initializing the restart process.
         *
         * This is based on the fact that, the result is only beneficial when
         *    xnew is good. In other words,
         *             if xnew is not good, then the
         *                restart might not be helpful.
         */

        if ( (flag==0) || (flag==1 && iterStep < nextRestartStep )){

            /* copy Ynew to Y, and xnew to x */
            memcpy(x, xnew, sizeof(float) * p);
            memcpy(Y, Ynew, sizeof(float) * YSize);

            /*
            printf("\n iterStep=%d, L=%2.5f, gap=%e", iterStep, L, *gap);
             */

        }
        else{
            /*
             * flag=1
             *
             * We allow the restart of the program.
             *
             * Here, Y is constructed as a subgradient of xnew, based on the
             *   assumption that Y might be a better choice than Ynew, provided
             *   that xnew is good enough.
             *
             */

            /*
             * compute the restarting point Y with xnew and Ynew
             *
             *void YFromx(float *Y,
             *            float *xnew, float *Ynew,
             *            float lambda2, int g, int *zeroGroupFlag,
             *            const int32_t *G, const OverlapGroup *w)
             */
            YFromx(Y, xnew, Ynew, lambda2, g, zeroGroupFlag, G, w);

            /*compute the solution with the starting point Y
             *
             *void xFromY(float *x, float *y,
             *            float *u, float *Y,
             *            int p, int g, int *zeroGroupFlag,
             *            const int32_t *G, const OverlapGroup *w)
             *
             */
            xFromY(x, y, u, Y, p, g, zeroGroupFlag, G, w);

            /*compute the duality at (x, Y)
             *
             * void dualityGap(float *gap, float *penalty2,
             *               float *x, float *Y, int g, int *zeroGroupFlag,
             *               const int32_t *G, const OverlapGroup *w, float lambda2)
             *
             */
            dualityGap(&gapR, &penalty2R, x, Y, g, zeroGroupFlag, G, w, lambda2);

            if (*gap< gapR){
                /*(xnew, Ynew) is better in terms of duality gap*/
                /* copy Ynew to Y, and xnew to x */
                memcpy(x, xnew, sizeof(float) * p);
                memcpy(Y, Ynew, sizeof(float) * YSize);

                /*In this case, we do not apply restart, as (x,Y) is not better
                 *
                 * We postpone the "restart" by giving a
                 *           "nextRestartStep"
                 */

                /*
                 * we test *gap here, in case *gap=0
                 */
                if (*gap <=tol)
                    break;
                else{
                    nextRestartStep=iterStep+ (int) sqrt(gapR / *gap);
                }
            }
            else{ /*we use (x, Y), as it is better in terms of duality gap*/
                *gap=gapR;
                *penalty2=penalty2R;
            }

            /*
            printf("\n iterStep=%d, L=%2.5f, gap=%e, gapR=%e", iterStep, L, *gap, gapR);
            */

        }

        /*
         * if the duality gap is within pre-specified parameter tol
         *
         * we terminate the algorithm
         */
        if (*gap <=tol)
            break;
    }

    penalty2[3]=iterStep;

    penalty2[4]=0;
    for(i=0;i<g;i++){
        if (zeroGroupFlag[i]==0)
            penalty2[4]=penalty2[4]+1;
        else{
            for(j=w[i].start ; j<= w[i].end; j++){
                if (x[ (int) G[j] ] !=0)
                    break;
            }

            if (j>w[i].end)
                penalty2[4]=penalty2[4]+1;
        }
    }

    /*
     * assign sign to the solution x
     */
    for(i=0;i<p;i++){
        if (entrySignFlag[i]==-1){
            x[i]=-x[i];
        }
    }
}

inline void overlapping_gd(float *x, float *gap, float *penalty2,
        float *v, int p, int g, float lambda1, float lambda2,
        const OverlapGroup *w, const int32_t *G, float *Y, int maxIter, int flag, float tol, OverlappingWorkspace<float>& ws){
    int YSize=w[g-1].end+1;
    ws.u.resize(p);
    ws.y.resize(p);
    ws.xnew.resize(p);
    ws.Ynew.resize(YSize);
    ws.zeroGroupFlag.resize(g);
    ws.entrySignFlag.resize(p);
    overlapping_gd_body(x, gap, penalty2, v, p, g, lambda1, lambda2, w, G, Y, maxIter, flag, tol,
        YSize, ws.u.data(), ws.y.data(), ws.xnew.data(), ws.Ynew.data(), ws.zeroGroupFlag.data(), ws.entrySignFlag.data());
}


/*
 *
 * do a gradient descent step based (x, Y) to get (xnew, Ynew)
 *
 * (x, Y) is known. Here we do a line search for determining the value of L
 *
 *  gradientDescentStep(float *xnew, float *Ynew,
        float *LL, float *u,
        float *x, float *Y, int p, int g, int * zeroGroupFlag,
        const int32_t *G, const OverlapGroup *w)
 *
 */


inline void gradientDescentStep(float *xnew, float *Ynew,
        float *LL, float *u, float *y, int *entrySignFlag, float lambda2,
        float *x, float *Y, int p, int g, int * zeroGroupFlag,
        const int32_t *G, const OverlapGroup *w){

    float twoNorm, temp, L=*LL, leftValue, rightValue;
    int i,j;



    while (1){

        /*
         * compute
         * Ynew = proj ( Y + x e^T / L )
         */
        for(i=0;i<g;i++){
            if(zeroGroupFlag[i]){ /*this group is non-zero*/

                twoNorm=0;
                for(j=w[i].start ; j<= w[i].end; j++){
                    Ynew[j]= Y[j] + x[ (int) G[j] ] / L;

                    twoNorm+=Ynew[j]*Ynew[j];
                }
                twoNorm=sqrt(twoNorm);

                if (twoNorm > lambda2 * w[i].weight ){
                    temp=lambda2 * w[i].weight / twoNorm;

                    for(j=w[i].start ; j<= w[i].end; j++)
                        Ynew[j]*=temp;
                }
            }
        }/*end of for(i=0;i<g;i++) */

        /*
         * compute xnew=max(u-Ynew * e, 0);
         *
         *void xFromY(float *x, float *y,
         *            float *u, float *Y,
         *            int p, int g, int *zeroGroupFlag,
         *            const int32_t *G, const OverlapGroup *w)
         */
        xFromY(xnew, y, u, Ynew, p, g, zeroGroupFlag, G, w);

        /* test whether L is appropriate*/
        leftValue=0;
        for(i=0;i<p;i++){
            if (entrySignFlag[i]){
                temp=xnew[i]-x[i];

                leftValue+= temp * ( 0.5 * temp + y[i]);
            }
        }

        rightValue=0;
        for(i=0;i<g;i++){
            if(zeroGroupFlag[i]){ /*this group is non-zero*/

                for(j=w[i].start ; j<= w[i].end; j++){
                    temp=Ynew[j]-Y[j];

                    rightValue+=temp * temp;
                }
            }
        }/*end of for(i=0;i<g;i++) */
        rightValue=rightValue/2;

        /*
        printf("\n leftValue =%e, rightValue=%e, L=%e", leftValue, rightValue, L);
         */

        if ( leftValue <= L * rightValue){

            temp= L * rightValue / leftValue;

            if (temp >5)
                L=L*0.8;

            break;
        }
        else{
            temp=leftValue / rightValue;

            if (L*2 <= temp)
                L=temp;
            else
                L=2*L;

            if ( L / g - 2* g >0 ){

                if (rightValue < 1e-16){
                    break;
                }
                else{

                printf("\n One Gradient Step: leftValue=%e, rightValue=%e, ratio=%e", leftValue, rightValue, temp);

                printf("\n L=%e > 2 * %d * %d. There might be a bug here. Otherwise, it is due to numerical issue.", L, g, g);

                break;
                }
            }
        }
    }

    *LL=L;
}

/*
 *
 * we use the accelerated gradient descent
 *
 */

// The body of overlapping_agd(), on scratch buffers that alias nothing else
// (as fresh malloc()s did): without __restrict the compiler must assume
// they might, and an olsg solve ran ~6% slower.
inline void overlapping_agd_body(float *x, float *gap, float *penalty2,
        float *v, int p, int g, float lambda1, float lambda2,
        const OverlapGroup *w, const int32_t *G, float *Y, int maxIter, int flag, float tol,
        int YSize, float *__restrict u, float *__restrict y, float *__restrict xnew, float *__restrict Ynew, float *__restrict xS, float *__restrict YS, float *__restrict Yp, int *__restrict zeroGroupFlag, int *__restrict entrySignFlag){

    int pp, gg;
    int i, j, iterStep;
    float twoNorm,temp, L=1, leftValue, rightValue, gapR, penalty2R;
    int nextRestartStep=0;

    float alpha, alphap=0.5, beta, gamma;
    /*
     * call the function to identify some zero entries
     *
     * entrySignFlag[i]=0 denotes that the corresponding entry is definitely zero
     *
     * zeroGroupFlag[i]=0 denotes that the corresponding group is definitely zero
     *
     */

    identifySomeZeroEntries(u, zeroGroupFlag, entrySignFlag,
            &pp, &gg,
            v, lambda1, lambda2,
            p, g, w, G);

    penalty2[1]=pp;
    penalty2[2]=gg;
    /*store pp and gg to penalty2[1] and penalty2[2]*/

    /*
     *-------------------
     *  Process Y
     *-------------------
     * We make sure that Y is feasible
     *    and if x_i=0, then set Y_{ij}=0
     */
    for(i=0;i<g;i++){

        if(zeroGroupFlag[i]){ /*this group is non-zero*/

            /*compute the two norm of the group*/
            twoNorm=0;

            for(j=w[i].start ; j<= w[i].end; j++){

                if (! u[ (int) G[j] ] )
                    Y[j]=0;

                twoNorm+=Y[j]*Y[j];
            }
            twoNorm=sqrt(twoNorm);

            if (twoNorm > lambda2 * w[i].weight ){
                temp=lambda2 * w[i].weight / twoNorm;

                for(j=w[i].start ; j<= w[i].end; j++)
                    Y[j]*=temp;
            }
        }
        else{ /*this group is zero*/
            for(j=w[i].start ; j<= w[i].end; j++)
                Y[j]=0;
        }
    }
    /*
     * set Ynew and Yp to zero
     *
     * in the following processing, we only operate, Yp, Y and Ynew in the
     * possibly non-zero groups by "if(zeroGroupFlag[i])"
     *
     */
    for(i=0;i<YSize;i++)
        YS[i]=Yp[i]=Ynew[i]=0;


    /*
     * ---------------
     *
     * we first do a gradient descent step for determing the value of an approporate L
     *
     * Also, we initialize gamma
     *
     * with Y, we compute a new Ynew
     *
     */


    /*
     * compute x=max(u-Y * e, 0);
     */
    xFromY(x, y, u, Y, p, g, zeroGroupFlag, G, w);
    /*
     * compute (xnew, Ynew) from (x, Y)
     *
     *
     * gradientDescentStep(float *xnew, float *Ynew,
        float *LL, float *u, float *y, int *entrySignFlag, float lambda2,
        float *x, float *Y, int p, int g, int * zeroGroupFlag,
        const int32_t *G, const OverlapGroup *w)
     */

    gradientDescentStep(xnew, Ynew,
        &L, u, y,entrySignFlag,lambda2,
        x, Y, p, g, zeroGroupFlag,
        G, w);

    /*
     * we have finished one gradient descent to get
     *
     * (x, Y) and (xnew, Ynew), where (xnew, Ynew) is
     *
     *    a gradient descent step based on (x, Y)
     *
     * we set (xp, Yp)=(x, Y)
     *
     *        (x, Y)= (xnew, Ynew)
     */

    /*memcpy(xp, x, sizeof(float) * p);*/
    memcpy(Yp, Y, sizeof(float) * YSize);

    /*memcpy(x, xnew, sizeof(float) * p);*/
    memcpy(Y, Ynew, sizeof(float) * YSize);

    gamma=L;

    /*
     * ------------------------------------
     * Accelerated Gradient Descent begins here
     * ------------------------------------
     */


     for(iterStep=0;iterStep<maxIter;iterStep++){


        while (1){


            /*
             * compute alpha as the positive root of
             *
             *     L * alpha^2 = (1-alpha) * gamma
             *
             */

            alpha= ( - gamma + sqrt( gamma * gamma + 4 * L * gamma ) ) / 2 / L;

            beta= gamma * (1-alphap)/ alphap / (gamma + L * alpha);

            /*
             * compute YS= Y + beta * (Y - Yp)
             *
             */
            for(i=0;i<g;i++){
                if(zeroGroupFlag[i]){ /*this group is non-zero*/

                    for(j=w[i].start ; j<= w[i].end; j++){

                        YS[j]=Y[j] + beta * (Y[j]-Yp[j]);

                    }
                }
            }/*end of for(i=0;i<g;i++) */


            /*
             * compute xS
             */
            xFromY(xS, y, u, YS, p, g, zeroGroupFlag, G, w);


             /*
             *
             * Ynew = proj ( YS + xS e^T / L )
             *
             */
            for(i=0;i<g;i++){
                if(zeroGroupFlag[i]){ /*this group is non-zero*/

                    twoNorm=0;
                    for(j=w[i].start ; j<= w[i].end; j++){

                        Ynew[j]= YS[j] + xS[ (int) G[j] ] / L;

                        twoNorm+=Ynew[j]*Ynew[j];
                    }
                    twoNorm=sqrt(twoNorm);

                    if (twoNorm > lambda2 * w[i].weight ){
                        temp=lambda2 * w[i].weight / twoNorm;

                        for(j=w[i].start ; j<= w[i].end; j++)
                            Ynew[j]*=temp;
                    }
                }
            }/*end of for(i=0;i<g;i++) */

            /*
             * compute xnew=max(u-Ynew * e, 0);
             *
             *void xFromY(float *x, float *y,
             *            float *u, float *Y,
             *            int p, int g, int *zeroGroupFlag,
             *            const int32_t *G, const OverlapGroup *w)
             */

            xFromY(xnew, y, u, Ynew, p, g, zeroGroupFlag, G, w);

            /* test whether L is appropriate*/
            leftValue=0;
            for(i=0;i<p;i++){
                if (entrySignFlag[i]){
                    temp=xnew[i]-xS[i];

                    leftValue+= temp * ( 0.5 * temp + y[i]);
                }
            }

            rightValue=0;
            for(i=0;i<g;i++){
                if(zeroGroupFlag[i]){ /*this group is non-zero*/

                    for(j=w[i].start ; j<= w[i].end; j++){
                        temp=Ynew[j]-YS[j];

                        rightValue+=temp * temp;
                    }
                }
            }/*end of for(i=0;i<g;i++) */
            rightValue=rightValue/2;

            if ( leftValue <= L * rightValue){

                temp= L * rightValue / leftValue;

                if (temp >5)
                    L=L*0.8;

                break;
            }
            else{
                temp=leftValue / rightValue;

                if (L*2 <= temp)
                    L=temp;
                else
                    L=2*L;



                if ( L / g - 2* g  >0 ){

                    if (rightValue < 1e-16){
                        break;
                    }
                    else{

                        printf("\n AGD: leftValue=%e, rightValue=%e, ratio=%e", leftValue, rightValue, temp);

                        printf("\n L=%e > 2 * %d * %d. There might be a bug here. Otherwise, it is due to numerical issue.", L, g, g);

                        break;
                    }
                }
            }
        }

        /* compute the duality gap at (xnew, Ynew)
         *
         * void dualityGap(float *gap, float *penalty2,
         *               float *x, float *Y, int g, int *zeroGroupFlag,
         *               const int32_t *G, const OverlapGroup *w, float lambda2)
         *
         */
        dualityGap(gap, penalty2,
                xnew, Ynew, g, zeroGroupFlag,
                G, w, lambda2);


        /*
         * if the duality gap is within pre-specified parameter tol
         *
         * we terminate the algorithm
         */
        if (*gap <=tol){

            memcpy(x, xnew, sizeof(float) * p);
            memcpy(Y, Ynew, sizeof(float) * YSize);

            break;
        }



        /*
         * flag =1 means restart
         *
         * flag =0 means with restart
         *
         * nextRestartStep denotes the next "step number" for
         *            initializing the restart process.
         *
         * This is based on the fact that, the result is only beneficial when
         *    xnew is good. In other words,
         *             if xnew is not good, then the
         *                restart might not be helpful.
         */

        if ( (flag==0) || (flag==1 && iterStep < nextRestartStep )){


            /*memcpy(xp, x, sizeof(float) * p);*/
            memcpy(Yp, Y, sizeof(float) * YSize);

            /*memcpy(x, xnew, sizeof(float) * p);*/
            memcpy(Y, Ynew, sizeof(float) * YSize);

            gamma=gamma * (1-alpha);

            alphap=alpha;

            /*
            printf("\n iterStep=%d, L=%2.5f, gap=%e", iterStep, L, *gap);
             */

        }
        else{
            /*
             * flag=1
             *
             * We allow the restart of the program.
             *
             * Here, Y is constructed as a subgradient of xnew, based on the
             *   assumption that Y might be a better choice than Ynew, provided
             *   that xnew is good enough.
             *
             */

            /*
             * compute the restarting point YS with xnew and Ynew
             *
             *void YFromx(float *Y,
             *            float *xnew, float *Ynew,
             *            float lambda2, int g, int *zeroGroupFlag,
             *            const int32_t *G, const OverlapGroup *w)
             */
            YFromx(YS, xnew, Ynew, lambda2, g, zeroGroupFlag, G, w);

            /*compute the solution with the starting point YS
             *
             *void xFromY(float *x, float *y,
             *            float *u, float *Y,
             *            int p, int g, int *zeroGroupFlag,
             *            const int32_t *G, const OverlapGroup *w)
             *
             */
            xFromY(xS, y, u, YS, p, g, zeroGroupFlag, G, w);

            /*compute the duality at (xS, YS)
             *
             * void dualityGap(float *gap, float *penalty2,
             *               float *x, float *Y, int g, int *zeroGroupFlag,
             *               const int32_t *G, const OverlapGroup *w, float lambda2)
             *
             */

            dualityGap(&gapR, &penalty2R, xS, YS, g, zeroGroupFlag, G, w, lambda2);

            if (*gap< gapR){
                /*(xnew, Ynew) is better in terms of duality gap*/

                /*In this case, we do not apply restart, as (xS,YS) is not better
                 *
                 * We postpone the "restart" by giving a
                 *           "nextRestartStep"
                 */

                /*memcpy(xp, x, sizeof(float) * p);*/
                memcpy(Yp, Y, sizeof(float) * YSize);

                /*memcpy(x, xnew, sizeof(float) * p);*/
                memcpy(Y, Ynew, sizeof(float) * YSize);

                gamma=gamma * (1-alpha);

                alphap=alpha;

                nextRestartStep=iterStep+ (int) sqrt(gapR / *gap);
            }
            else{
                /*we use (xS, YS), as it is better in terms of duality gap*/

                *gap=gapR;
                *penalty2=penalty2R;

                if (*gap <=tol){

                    memcpy(x, xS, sizeof(float) * p);
                    memcpy(Y, YS, sizeof(float) * YSize);

                    break;
                }else{
                    /*
                     * we do a gradient descent based on  (xS, YS)
                     *
                     */

                    /*
                     * compute (x, Y) from (xS, YS)
                     *
                     *
                     * gradientDescentStep(float *xnew, float *Ynew,
                     * float *LL, float *u, float *y, int *entrySignFlag, float lambda2,
                     * float *x, float *Y, int p, int g, int * zeroGroupFlag,
                     * const int32_t *G, const OverlapGroup *w)
                     */
                    gradientDescentStep(x, Y,
                            &L, u, y, entrySignFlag,lambda2,
                            xS, YS, p, g, zeroGroupFlag,
                            G, w);

                    /*memcpy(xp, xS, sizeof(float) * p);*/
                    memcpy(Yp, YS, sizeof(float) * YSize);

                    gamma=L;

                    alphap=0.5;

                }


            }

            /*
             * printf("\n iterStep=%d, L=%2.5f, gap=%e, gapR=%e", iterStep, L, *gap, gapR);
             */

        }/* flag =1*/

    } /* main loop */

    penalty2[3]=iterStep+1;

    /*
     * get the number of nonzero groups
     */

    penalty2[4]=0;
    for(i=0;i<g;i++){
        if (zeroGroupFlag[i]==0)
            penalty2[4]=penalty2[4]+1;
        else{
            for(j=w[i].start ; j<= w[i].end; j++){
                if (x[ (int) G[j] ] !=0)
                    break;
            }

            if (j>w[i].end)
                penalty2[4]=penalty2[4]+1;
        }
    }


    /*
     * assign sign to the solution x
     */
    for(i=0;i<p;i++){
        if (entrySignFlag[i]==-1){
            x[i]=-x[i];
        }
    }

    /*free (xp);*/
}

inline void overlapping_agd(float *x, float *gap, float *penalty2,
        float *v, int p, int g, float lambda1, float lambda2,
        const OverlapGroup *w, const int32_t *G, float *Y, int maxIter, int flag, float tol, OverlappingWorkspace<float>& ws){
    int YSize=w[g-1].end+1;
    ws.u.resize(p);
    ws.y.resize(p);
    ws.xnew.resize(p);
    ws.Ynew.resize(YSize);
    ws.xS.resize(p);
    ws.YS.resize(YSize);
    ws.Yp.resize(YSize);
    ws.zeroGroupFlag.resize(g);
    ws.entrySignFlag.resize(p);
    overlapping_agd_body(x, gap, penalty2, v, p, g, lambda1, lambda2, w, G, Y, maxIter, flag, tol,
        YSize, ws.u.data(), ws.y.data(), ws.xnew.data(), ws.Ynew.data(), ws.xS.data(), ws.YS.data(), ws.Yp.data(), ws.zeroGroupFlag.data(), ws.entrySignFlag.data());
}



/*
 * This is main function for the projection
 *
 * It calls overlapping_gd and overlapping_agd based on flag
 *
 *
 */

inline void overlapping(float *x, float *gap, float *penalty2,
        float *v, int p, int g, float lambda1, float lambda2,
        const OverlapGroup *w, const int32_t *G, float *Y, int maxIter, int flag, float tol, OverlappingWorkspace<float>& ws){
    switch(flag){
        case 0:
        case 1:
            overlapping_gd(x, gap, penalty2,
            v,  p, g, lambda1, lambda2,
            w, G, Y, maxIter, flag,tol, ws);
            break;
        case 2:
        case 3:

            overlapping_agd(x, gap, penalty2,
            v,  p, g, lambda1, lambda2,
            w, G, Y, maxIter, flag-2,tol, ws);

            break;
        default:
            /* printf("\n Wrong flag! The value of flag should be 0,1,2,3. The program uses flag=2.");*/

            overlapping_agd(x, gap, penalty2,
            v,  p, g, lambda1, lambda2,
            w, G, Y, maxIter, 0,tol, ws);
            break;
    }


}

