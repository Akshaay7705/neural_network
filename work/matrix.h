#pragma once
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <vector>

template<class T> class Matrix {
public:
    size_t rows=0, cols=0;
    std::vector<T> v;
    Matrix()=default;
    Matrix(size_t r,size_t c,T x=T{}):rows(r),cols(c),v(r*c,x){}
    T& operator()(size_t r,size_t c){return v[r*cols+c];}
    const T& operator()(size_t r,size_t c)const{return v[r*cols+c];}
    void fill(T x){std::fill(v.begin(),v.end(),x);}
};
template<class T> Matrix<T> matmul(const Matrix<T>& a,const Matrix<T>& b){assert(a.cols==b.rows); Matrix<T> c(a.rows,b.cols); for(size_t i=0;i<a.rows;++i) for(size_t k=0;k<a.cols;++k){T x=a(i,k); for(size_t j=0;j<b.cols;++j)c(i,j)+=x*b(k,j);} return c;}
template<class T> Matrix<T> matmul_AT_B(const Matrix<T>& a,const Matrix<T>& b){assert(a.rows==b.rows); Matrix<T> c(a.cols,b.cols); for(size_t k=0;k<a.rows;++k)for(size_t i=0;i<a.cols;++i){T x=a(k,i);for(size_t j=0;j<b.cols;++j)c(i,j)+=x*b(k,j);}return c;}
template<class T> Matrix<T> matmul_A_BT(const Matrix<T>& a,const Matrix<T>& b){assert(a.cols==b.cols);Matrix<T> c(a.rows,b.rows);for(size_t i=0;i<a.rows;++i)for(size_t k=0;k<a.cols;++k){T x=a(i,k);for(size_t j=0;j<b.rows;++j)c(i,j)+=x*b(j,k);}return c;}
template<class T> void add_bias(Matrix<T>& a,const Matrix<T>& b){assert(b.rows==1&&b.cols==a.cols);for(size_t i=0;i<a.rows;++i)for(size_t j=0;j<a.cols;++j)a(i,j)+=b(0,j);}
template<class T> Matrix<T> hadamard(const Matrix<T>& a,const Matrix<T>& b){assert(a.rows==b.rows&&a.cols==b.cols);Matrix<T> c(a.rows,a.cols);for(size_t i=0;i<a.v.size();++i)c.v[i]=a.v[i]*b.v[i];return c;}
