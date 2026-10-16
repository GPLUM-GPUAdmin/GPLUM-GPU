#pragma once

PS::F64 pow2(PS::S32 x)
{
    if ( x == 0 ){
        return 1.;
    } else if ( x > 0 ) {
        return 2.*pow2(x-1);
    } else {
        return 0.5*pow2(x+1);
    }
}

inline PS::F64 calcErf(PS::F64 x)
{
    const PS::F64 p  = 0.47047;
    const PS::F64 a1 = 0.3480242;
    const PS::F64 a2 = -0.0958798;
    const PS::F64 a3 = 0.7478556;
    PS::F64 t = 1./(1.+p*x);

    return 1. - ( a1*t + a2*t*t + a3*t*t*t )*exp(-x*x);
}

inline PS::F64 getGaussian(PS::F64 sigma)
{
    // Half-normal magnitude |N(0,sigma)| via Box-Muller.
    // The previous erfinv-by-Newton scheme overflowed exp(X*X) and returned
    // NaN/Inf for drand48() samples in the far tail (R -> 1).
    PS::F64 u1;
    do { u1 = drand48(); } while ( u1 <= 0. );
    PS::F64 u2 = drand48();
    return sigma * sqrt(-2.*log(u1)) * fabs(cos(2.*M_PI*u2));
}

PS::F64 getvalue(std::string value,
                 PS::F64 MKS_UNIT,
                 PS::F64 CGS_UNIT)
{
    PS::F64 result = 1.;
    std::vector<std::string> numer, denom;
    numer.clear();
    denom.clear();

    if ( value.size() > 3 ){
        std::string last3 = value.substr(value.size()-3, 3);
        if ( last3 == "MKS" || last3 == "mks" ) {
            result /= MKS_UNIT;
            value.erase(value.end()-3, value.end());
        }
        if ( last3 == "CGS" || last3 == "cgs" ) {
            result /= CGS_UNIT;
            value.erase(value.end()-3, value.end());
        }
    }

    PS::S32 begin = 0;
    PS::F64 x = 0;
    bool isNumer = true;
    PS::S32 size = value.size();
    for ( PS::S32 i=0; i<size+1; i++ ){
        if ( i == size || value[i] == '*' || value[i] == '/' ){
            std::string x_str = value.substr(begin, i-begin);
            
            if ( x_str.size() > 2 && x_str.substr(0, 2) == "2^" ) {
                x = pow2( std::atoi( x_str.substr(2, x_str.size()-2).c_str() ) );
            } else {
                x = std::atof( x_str.c_str() );
            }
            begin = i+1;

            if ( isNumer ) {
                result *= x;
            } else {
                result /= x;
            }
            
            if ( value[i] == '*' ) isNumer = true;
            if ( value[i] == '/' ) isNumer = false;
        }
    }
    
    return result;
}

void errorMessage(std::string ermg){
    //if ( PS::Comm::getRank() == 0 ){
#ifdef MONAR
    std::cerr << "    ^---^     /-------------------------------------------------------" << std::endl
              << "  ( ;' A ')/ < ****** " << ermg << " ******" << std::endl
              << "              \\_______________________________________________________" << std::endl;
#else
    std::cerr << " ****** " << ermg << " ******" << std::endl;
#endif
    //}
}

void errorMessage(std::string ermg, std::string ermg1){
    //if ( PS::Comm::getRank() == 0 ){
#ifdef MONAR
    std::cerr << "    ^---^     /-------------------------------------------------------" << std::endl
              << "  ( ;' A ')/ < ****** " << ermg << std::endl
              << "             |        " << ermg1 << " ******" << std::endl
              << "              \\_______________________________________________________" << std::endl;
#else
    std::cerr << " ****** " << ermg << std::endl
              << "        " << ermg1 << " ******" << std::endl;
#endif
    //}
}

void successMessage(std::string scmg){
    //if ( PS::Comm::getRank() == 0 ){
#ifdef MONAR
    std::cerr << "    ^---^     /-------------------------------------------------------" << std::endl
              << "  (  ' v ')/ < ****** " << scmg << " ******" << std::endl
              << "              \\_______________________________________________________" << std::endl;
#else
    std::cerr << " ****** " << scmg << " ******" << std::endl;
#endif
    //}
}

void successMessage(std::string scmg, std::string scmg1){
    //if ( PS::Comm::getRank() == 0 ){
#ifdef MONAR
    std::cerr << "    ^---^     /-------------------------------------------------------" << std::endl
              << "  (  ' v ')/ < ****** " << scmg << std::endl
              << "             |        " << scmg1 << " ******" << std::endl
              << "              \\_______________________________________________________" << std::endl;
#else
    std::cerr << " ****** " << scmg << std::endl
              << "        " << scmg1 << " ******" << std::endl;
#endif
    //}
}
