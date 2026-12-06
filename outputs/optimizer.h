#pragma once
#include "layers.h"
#include <string>
template<class T> struct Optimizer {
 std::string kind; T lr,beta1=T(.9),beta2=T(.999),eps=T(1e-8),momentum=T(.9); size_t step=0;
 std::vector<Matrix<T>> mw,vw,mb,vb;
 Optimizer(std::string k,T rate,const std::vector<Dense<T>*>& ls):kind(k),lr(rate){for(auto l:ls){mw.emplace_back(l->W.rows,l->W.cols);vw.emplace_back(l->W.rows,l->W.cols);mb.emplace_back(1,l->b.cols);vb.emplace_back(1,l->b.cols);}}
 void update(const std::vector<Dense<T>*>& ls,T decay){++step;for(size_t q=0;q<ls.size();++q){auto l=ls[q];for(size_t i=0;i<l->W.v.size();++i){T g=l->dW.v[i]+decay*l->W.v[i];if(kind=="adam"){mw[q].v[i]=beta1*mw[q].v[i]+(1-beta1)*g;vw[q].v[i]=beta2*vw[q].v[i]+(1-beta2)*g*g;T mh=mw[q].v[i]/(1-std::pow(beta1,T(step))),vh=vw[q].v[i]/(1-std::pow(beta2,T(step)));l->W.v[i]-=lr*mh/(std::sqrt(vh)+eps);}else{vw[q].v[i]=momentum*vw[q].v[i]+g;l->W.v[i]-=lr*vw[q].v[i];}}for(size_t i=0;i<l->b.v.size();++i){T g=l->db.v[i];if(kind=="adam"){mb[q].v[i]=beta1*mb[q].v[i]+(1-beta1)*g;vb[q].v[i]=beta2*vb[q].v[i]+(1-beta2)*g*g;T mh=mb[q].v[i]/(1-std::pow(beta1,T(step))),vh=vb[q].v[i]/(1-std::pow(beta2,T(step)));l->b.v[i]-=lr*mh/(std::sqrt(vh)+eps);}else{vb[q].v[i]=momentum*vb[q].v[i]+g;l->b.v[i]-=lr*vb[q].v[i];}}}}
};
