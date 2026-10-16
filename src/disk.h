#pragma once

#if defined(TYPE_I_MIGRATION) && !defined(GAS_DRAG)
#error "TYPE_I_MIGRATION requires gas_drag = yes (GAS_DRAG): it uses the gas-disk model and the acc_gd infrastructure."
#endif

class SolidDisk{
public:
    static PS::S32 n_init;
    static PS::F64 m_init;

    static PS::F64 p;
    //static PS::F64 f_in; 
    //static PS::F64 f_out;
    static PS::F64 f_dust;
    static PS::F64 eta_ice;
    static PS::F64 a_in;
    static PS::F64 a_out;
    static PS::F64 a_ice;

    static PS::F64 ecc_hill;
    static PS::F64 inc_hill;

    static void readParameter(std::string name,
                              std::string value){
        if ( name == "n_init" ) n_init = std::atoi(value.c_str());
        if ( name == "m_init" ) m_init = getvalue(value, M_MKS, M_CGS);
        if ( name == "p" ) p = getvalue(value, 1., 1.);
        if ( name == "f_dust" ) f_dust = getvalue(value, 1., 1.);
        if ( name == "eta_ice" ) eta_ice = getvalue(value, 1., 1.);
        if ( name == "a_in" ) a_in = getvalue(value, L_MKS, L_CGS);
        if ( name == "a_out" ) a_out = getvalue(value, L_MKS, L_CGS);
        if ( name == "a_ice" ) a_ice = getvalue(value, L_MKS, L_CGS);
        if ( name == "ecc_hill" ) ecc_hill = getvalue(value, 1., 1.);
        if ( name == "inc_hill" ) inc_hill = getvalue(value, 1., 1.);
    }
    static void broadcastParameter(){
        PS::F64 param[9] = {m_init, p, f_dust, eta_ice, a_in, a_out, a_ice, ecc_hill, inc_hill};
        PS::Comm::broadcast(&n_init, 1);
        PS::Comm::broadcast(param, 9);
        m_init   = param[0];
        p        = param[1];
        f_dust   = param[2];
        eta_ice  = param[3];
        a_in     = param[4];
        a_out    = param[5];
        a_ice    = param[6];
        ecc_hill = param[7];
        inc_hill = param[8];
    }
    static void showParameter(std::ostream & fout = std::cout) {
        fout << std::scientific << std::setprecision(15)
             << "n_init        = " << n_init << std::endl
             << "m_init        = " << m_init << "\t(" << m_init*M_CGS << " g)" << std::endl
             << "p             = " << p << std::endl
             << "f_dust        = " << f_dust << std::endl
             << "eta_ice       = " << eta_ice << std::endl
             << "a_in          = " << a_in << std::endl
             << "a_out         = " << a_out << std::endl
             << "a_ice         = " << a_ice << std::endl
             << "ecc_hill      = " << ecc_hill << std::endl
             << "inc_hill      = " << inc_hill << std::endl;
    }

    static PS::F64 calcDustMass(const PS::F64 a0,
                                const PS::F64 a1,
                                const bool inIce) {
        const PS::F64 L_CGS = 14959787070000;
        const PS::F64 M_CGS = 1.9884e33;
        
        if ( a1 < a0 ) return 0.;
        if ( inIce ) {
            const PS::F64 coef_in = 10. * f_dust /M_CGS*L_CGS*L_CGS;
            return 2.*M_PI*coef_in/(2.-p) * ( pow(a1, 2.-p) - pow(a0, 2.-p) );
        } else {
            const PS::F64 coef_out = 10. * f_dust * eta_ice /M_CGS*L_CGS*L_CGS;
            return 2.*M_PI*coef_out/(2.-p) * ( pow(a1, 2.-p) - pow(a0, 2.-p) );
        }
    }

    static PS::F64 getSemimajorAxis(const PS::F64 a0,
                                    const PS::F64 a1) {
        assert ( a0 < a1 );
        PS::F64 R = drand48();
        
        if ( p != 2 ){
            return pow( (pow(a1,2.-p) - pow(a0,2.-p)) * R + pow(a0,2.-p), 1./(2.-p) );
        } else {
            return exp( (log(a1) - log(a0)) * R + log(a0) );
        }
    }

    template <class Tpsys>
    static void createInitialCondition(Tpsys & pp, PS::S32 seed = 0){
        const PS::F64 m_sun = FP_t::m_sun;
        PS::F64 m_in  = 0.;
        PS::F64 m_out = 0.;
        PS::S32 n_in  = 0;

        ////////////////////////////////////
        /*   Set Particle Mass & Number   */
        ////////////////////////////////////
        if ( a_out < a_ice ) {
            m_in = calcDustMass(a_in, a_out, true);
            m_out = 0.;
        } else if ( a_ice < a_in ) {
            m_in = 0.;
            m_out = calcDustMass(a_in, a_out, false);
        } else {
            m_in  = calcDustMass(a_in,  a_ice, true);
            m_out = calcDustMass(a_ice, a_out, false);
        }

        assert( n_init >= 0 );
        assert( m_init >= 0. );
        if ( m_init == 0. ) {
            assert( n_init > 0 );
            m_init = (m_in + m_out) / n_init;
        }
        if ( n_init == 0 ){
            assert( m_init > 0. );
            n_init = (m_in + m_out) / m_init;
        }

        n_in = (PS::S32)round(m_in/(m_in + m_out) * n_init);

#ifdef DISTRIBUTED_IO
        ////////////////////////////////
        /*   Create Particle System   */
        /*   (Distributed Generation) */
        ////////////////////////////////
        PS::S32 rank  = PS::Comm::getRank();
        PS::S32 nproc = PS::Comm::getNumberOfProc();
        PS::S32 n_per = n_init / nproc;
        PS::S32 rem   = n_init % nproc;
        PS::S32 i_start = rank * n_per + std::min(rank, rem);
        PS::S32 n_local = n_per + (rank < rem ? 1 : 0);

        srand48(seed + rank);

        pp.setNumberOfParticleLocal(n_local);
        for ( PS::S32 ii=0; ii<n_local; ii++ ){
            PS::S32 i = i_start + ii;
            pp[ii].id = i;
            pp[ii].mass = m_init;

            PS::F64 ax;
            PS::F64 h = pow(pp[ii].mass/(3.*m_sun), 1./3.);
            if ( a_out < a_ice || a_ice < a_in ) {
                ax = getSemimajorAxis(a_in, a_out);
            } else {
                if ( i < n_in ) {
                    ax = getSemimajorAxis(a_in, a_ice);
                } else {
                    ax = getSemimajorAxis(a_ice, a_out);
                }
            }
            PS::F64 ecc = getGaussian(ecc_hill*h);
            PS::F64 inc = getGaussian(inc_hill*h);

            PS::F64 l   = 2 * M_PI * drand48();
            PS::F64 u   = solveKeplerEq(l, ecc);
            PS::F64 omg = 2 * M_PI * drand48();
            PS::F64 OMG = 2 * M_PI * drand48();

            PS::F64 n = sqrt(m_sun / (ax*ax*ax));

            PS::F64vec P, Q;
            P.x =  cos(omg)*cos(OMG) - sin(omg)*sin(OMG)*cos(inc);
            P.y =  cos(omg)*sin(OMG) + sin(omg)*cos(OMG)*cos(inc);
            P.z =  sin(omg)*sin(inc);
            Q.x = -sin(omg)*cos(OMG) - cos(omg)*sin(OMG)*cos(inc);
            Q.y = -sin(omg)*sin(OMG) + cos(omg)*cos(OMG)*cos(inc);
            Q.z =  cos(omg)*sin(inc);

            orbitalElement2PosVel(pp[ii].pos, pp[ii].vel, m_sun,
                                  ax, ecc, n, u, P, Q);

            // Bulk density: rocky inside the ice line, icy outside
            // (dens_ice = 0 means the same density everywhere), so
            // equal-mass planetesimals have different sizes across a_ice.
            const PS::F64 dens_p =
                ( FP_t::dens_ice > 0. && ax >= a_ice ) ? FP_t::dens_ice
                                                       : FP_t::dens;
            pp[ii].setRPlanet(dens_p);
        }
#else
        if ( PS::Comm::getRank() == 0 ){
            ////////////////////////////////
            /*   Create Particle System   */
            ////////////////////////////////
            pp.setNumberOfParticleLocal(n_init);

            for ( PS::S32 i=0; i<n_init; i++ ){
                pp[i].id = i;
                pp[i].mass = m_init;

                // set orbital element
                PS::F64 ax;
                PS::F64 h = pow(pp[i].mass/(3.*m_sun), 1./3.);
                if ( a_out < a_ice || a_ice < a_in ) {
                    ax = getSemimajorAxis(a_in, a_out);
                } else {
                    if ( i < n_in ) {
                        ax = getSemimajorAxis(a_in, a_ice);
                    } else {
                        ax = getSemimajorAxis(a_ice, a_out);
                    }
                }
                PS::F64 ecc = getGaussian(ecc_hill*h);
                PS::F64 inc = getGaussian(inc_hill*h);

                PS::F64 l   = 2 * M_PI * drand48();
                PS::F64 u   = solveKeplerEq(l, ecc);
                PS::F64 omg = 2 * M_PI * drand48();
                PS::F64 OMG = 2 * M_PI * drand48();

                PS::F64 n = sqrt(m_sun / (ax*ax*ax));

                PS::F64vec P, Q;
                P.x =  cos(omg)*cos(OMG) - sin(omg)*sin(OMG)*cos(inc);
                P.y =  cos(omg)*sin(OMG) + sin(omg)*cos(OMG)*cos(inc);
                P.z =  sin(omg)*sin(inc);
                Q.x = -sin(omg)*cos(OMG) - cos(omg)*sin(OMG)*cos(inc);
                Q.y = -sin(omg)*sin(OMG) + cos(omg)*cos(OMG)*cos(inc);
                Q.z =  cos(omg)*sin(inc);

                orbitalElement2PosVel(pp[i].pos, pp[i].vel, m_sun,
                                      ax, ecc, n, u, P, Q);

                // Bulk density: rocky inside the ice line, icy outside
                // (dens_ice = 0 means the same density everywhere)
                const PS::F64 dens_p =
                    ( FP_t::dens_ice > 0. && ax >= a_ice ) ? FP_t::dens_ice
                                                           : FP_t::dens;
                pp[i].setRPlanet(dens_p);
            }
        } else {
            pp.setNumberOfParticleLocal(0);
        }
#endif
    }
};

PS::S32 SolidDisk::n_init = 0;
PS::F64 SolidDisk::m_init = 0.;
PS::F64 SolidDisk::p      = 1.5;
PS::F64 SolidDisk::f_dust  = 0.71;
PS::F64 SolidDisk::eta_ice = 30./7.1;
PS::F64 SolidDisk::a_in  = 0.98;
PS::F64 SolidDisk::a_out = 1.02;
PS::F64 SolidDisk::a_ice = 2.0;
PS::F64 SolidDisk::ecc_hill  = 2.0;
PS::F64 SolidDisk::inc_hill  = 1.0;


class GasDisk{
public:
    static PS::F64 alpha_gas;
    static PS::F64 beta_gas;
    static PS::F64 f_gas;
    static PS::F64 tau_gas;
    static PS::F64 C_d;
    static PS::F64 mu;
    static PS::F64 L_star;    // stellar luminosity [L_sun]; scales the disk
                              // temperature as T ∝ L^{1/4} (c_s ∝ L^{1/8}),
                              // entering the drag, eta, and Type-I timescales

    static PS::F64 r_cav_gas;   // inner cavity: rho *= (1+tanh((r-r_cav)/dr))/2
                                //  (0 = no inner cavity)
    static PS::F64 dr_cav_gas;  // transition width of the inner cavity
    static PS::F64 r_out_gas;   // outer edge: rho = 0 for r > r_out_gas
                                //  (sharp cut; 0 = no outer edge)
    // Type-I migration (Ida et al. 2020; used only when TYPE_I_MIGRATION):
    static PS::F64 m_typeI;   // mass threshold above which Type-I acts
    static PS::F64 f_typeI;   // efficiency factor multiplying the migration
                              // rate 1/tau_a (1 = nominal; <1 slows migration)

    PS::F64 coef_rho_gas;
    PS::F64 coef_cs_vk;
    PS::F64 coef_acc_gd;

    GasDisk(){
        const PS::F64 L_CGS = 14959787070000;
        const PS::F64 M_CGS = 1.9884e33;
        const PS::F64 T     = 365.25*24.*60.*60./(2.*M_PI);

        coef_rho_gas = 1.4e-9 * f_gas /M_CGS*L_CGS*L_CGS*L_CGS;

        const PS::F64 k_B = 1.380649e-16 /(M_CGS*L_CGS*L_CGS)*T*T;
        const PS::F64 N_A = 6.022140857e23;
        const PS::F64 m_H = 1./N_A /M_CGS;
        PS::F64 coef_cs = sqrt(k_B * 280 / (mu * m_H));
        PS::F64 coef_vk = sqrt(FP_t::m_sun);
        coef_cs_vk = coef_cs / coef_vk;

        coef_acc_gd = 0.5*C_d*M_PI;

        if ( PS::Comm::getRank() == 0 ) {
            std::cout << "rho_gas at 1 AU = " << coef_rho_gas << std::endl
                      << "cs/vk at 1 AU   = " << coef_cs_vk << std::endl;
        }
    }

    static void readParameter(std::string name,
                              std::string value){
        if ( name == "alpha_gas" ) alpha_gas = getvalue(value, 1., 1.);
        if ( name == "beta_gas" ) beta_gas = getvalue(value, 1., 1.);
        if ( name == "f_gas" ) f_gas = getvalue(value, 1., 1.);
        if ( name == "tau_gas" ) tau_gas = getvalue(value, T_MKS, T_CGS);
        if ( name == "C_d" ) C_d = getvalue(value, 1., 1.);
        if ( name == "mu" ) mu = getvalue(value, 1., 1.);
        if ( name == "L_star" ) L_star = getvalue(value, 1., 1.);
        if ( name == "r_cav_gas" ) r_cav_gas = getvalue(value, L_MKS, L_CGS);
        if ( name == "dr_cav_gas" ) dr_cav_gas = getvalue(value, L_MKS, L_CGS);
        if ( name == "r_out_gas" ) r_out_gas = getvalue(value, L_MKS, L_CGS);
        if ( name == "m_typeI" ) m_typeI = getvalue(value, M_MKS, M_CGS);
        if ( name == "f_typeI" ) f_typeI = getvalue(value, 1., 1.);
    }
    static void broadcastParameter(){
        PS::F64 param[12] = {alpha_gas, beta_gas, f_gas, tau_gas, C_d, mu,
                             L_star, r_cav_gas, dr_cav_gas, r_out_gas,
                             m_typeI, f_typeI};
        PS::Comm::broadcast(param, 12);
        alpha_gas  = param[0];
        beta_gas   = param[1];
        f_gas      = param[2];
        tau_gas    = param[3];
        C_d        = param[4];
        mu         = param[5];
        L_star     = param[6];
        r_cav_gas  = param[7];
        dr_cav_gas = param[8];
        r_out_gas  = param[9];
        m_typeI    = param[10];
        f_typeI    = param[11];
    }
    static void showParameter(std::ostream & fout = std::cout) {
        fout << std::scientific << std::setprecision(15)
             << "alpha_gas     = " << alpha_gas << std::endl
             << "beta_gas      = " << beta_gas << std::endl
             << "f_gas         = " << f_gas << std::endl
             << "tau_gas       = " << tau_gas << "\t(" << tau_gas/(2.*MY_PI) << " year)" << std::endl
             << "C_d           = " << C_d << std::endl
             << "mu            = " << mu << std::endl
             << "L_star        = " << L_star << std::endl
             << "r_cav_gas     = " << r_cav_gas << std::endl
             << "dr_cav_gas    = " << dr_cav_gas << std::endl
             << "r_out_gas     = " << r_out_gas << std::endl;
#ifdef TYPE_I_MIGRATION
        fout << "m_typeI       = " << m_typeI << std::endl
             << "f_typeI       = " << f_typeI << std::endl
             << "(Type-I slopes from the gas model: p = "
             << alpha_gas - 0.5*(3. - beta_gas) << ", q = " << beta_gas
             << ")" << std::endl;
#endif
    }

#ifdef TYPE_I_MIGRATION
    // Type-I migration and eccentricity/inclination damping following the
    // prescription of Ida et al. (2020, MNRAS 494, 5666)
    template <class Tptcl>
    PS::F64vec typeIAcc(const Tptcl & pi,
                        const PS::F64vec & v_eval,
                        const PS::F64 r,
                        const PS::F64 r_inv,
                        const PS::F64 rho_gas,
                        const PS::F64 h) const {
        if ( pi.mass < m_typeI || pi.mass == 0. ) return PS::F64vec(0.);

        const PS::F64 mu_sun = FP_t::m_sun;

        // Orbital elements from the instantaneous position and velocity
        const PS::F64 R  = sqrt(pi.pos*pi.pos);
        const PS::F64 v2 = v_eval*v_eval;
        const PS::F64 rv = pi.pos*v_eval;
        const PS::F64 a_inv = 2./R - v2/mu_sun;
        if ( a_inv <= 0. ) return PS::F64vec(0.);        // unbound orbit
        const PS::F64 ecc2 = (1.-R*a_inv)*(1.-R*a_inv) + rv*rv*a_inv/mu_sun;
        const PS::F64 ecc  = sqrt(std::max(ecc2, 0.));
        const PS::F64vec Lv(pi.pos.y*v_eval.z - pi.pos.z*v_eval.y,
                            pi.pos.z*v_eval.x - pi.pos.x*v_eval.z,
                            pi.pos.x*v_eval.y - pi.pos.y*v_eval.x);
        const PS::F64 L_abs = sqrt(Lv*Lv);
        const PS::F64 inc = ( L_abs > 0. )
            ? acos(std::min(1., std::max(-1., Lv.z/L_abs))) : 0.;

        // Disk quantities from the shared gas model
        const PS::F64 Sigma = sqrt(2.*M_PI) * rho_gas * h * r;
        const PS::F64 Omega = sqrt(mu_sun * r_inv) * r_inv;
        const PS::F64 p_s = alpha_gas - 0.5*(3. - beta_gas);   // Sigma slope
        const PS::F64 q_t = beta_gas;                          // T slope
        const PS::F64 Ct = 2.73 + 1.08*p_s + 0.87*q_t;
        const PS::F64 Cm = 6.*(2.*p_s - q_t + 2.);

        // Damping/migration timescales (Ida et al. 2020)
        const PS::F64 e_hat = ecc/h, i_hat = inc/h;
        const PS::F64 ei2 = e_hat*e_hat + i_hat*i_hat;
        const PS::F64 t_wave_inv =
            (pi.mass/mu_sun) * (Sigma*r*r/mu_sun) * Omega / (h*h*h*h);
        const PS::F64 tau_e_inv = 0.780 * t_wave_inv
            / (1. + ei2*sqrt(ei2)/15.);
        const PS::F64 tau_i_inv = 0.544 * t_wave_inv
            / (1. + ei2*sqrt(ei2)/21.5);
        const PS::F64 tau_a_inv = f_typeI * Ct*h*h * t_wave_inv
            / (1. + (Ct/Cm)*sqrt(ei2));

        // Acceleration: azimuthal torque (migration) + damping of the
        // velocity relative to circular Keplerian (e) and of v_z (i)
        const PS::F64vec er ( pi.pos.x*r_inv, pi.pos.y*r_inv, 0.);
        const PS::F64vec ephi(-pi.pos.y*r_inv, pi.pos.x*r_inv, 0.);
        const PS::F64 vk_abs = sqrt(mu_sun * r_inv);
        const PS::F64 v_r   = v_eval.x*er.x   + v_eval.y*er.y;
        const PS::F64 v_phi = v_eval.x*ephi.x + v_eval.y*ephi.y;
        PS::F64vec acc_ti = -0.5*vk_abs*tau_a_inv*ephi
                            - tau_e_inv*( v_r*er + (v_phi - vk_abs)*ephi );
        acc_ti.z = -v_eval.z * tau_i_inv;

        return acc_ti;
    }
#endif

    template <class Tptcl>
    PS::F64vec gasAcc(const Tptcl & pi,
                      const PS::F64vec & v_eval,
                      const PS::F64 r,
                      const PS::F64 r_inv,
                      const PS::F64 rho_gas,
                      const PS::F64 cs_vk,
                      const PS::F64vec & vgas) const {
        if ( pi.mass == 0. ) return PS::F64vec(0.);
        PS::F64vec u = v_eval - vgas;
        PS::F64vec agd = -coef_acc_gd * pi.r_planet * pi.r_planet
            * rho_gas * sqrt(u*u) * u / pi.mass;
#ifdef TYPE_I_MIGRATION
        agd += typeIAcc(pi, v_eval, r, r_inv, rho_gas, cs_vk);
#endif
        return agd;
    }

    template <class Tpsys>
    void calcGasDrag(Tpsys & pp,
                     PS::F64 time,
                     PS::F64 L = L_star,
                     bool clear=true){

        const PS::S32 n_loc = pp.getNumberOfParticleLocal();
        const PS::F64 L_pow_eighth = pow(L, 1./8.);

#pragma omp parallel for
        for(PS::S32 i=0; i<n_loc; i++){
            PS::F64 r2 = pp[i].pos.x*pp[i].pos.x + pp[i].pos.y*pp[i].pos.y;
            PS::F64 r_inv = 1./sqrt(r2);
            PS::F64 r = r2 * r_inv;
            PS::F64 rho_gas = coef_rho_gas * pow(r, -alpha_gas);
            if ( tau_gas != 0. ) rho_gas *= exp(-time / tau_gas);
            // Radial edges of the gas disk (suppress drag AND Type-I):
            // smooth tanh inner cavity, sharp outer cut
            if ( r_cav_gas > 0. )
                rho_gas *= 0.5*(1. + tanh((r - r_cav_gas)/dr_cav_gas));
            if ( r_out_gas > 0. && r > r_out_gas ) rho_gas = 0.;

            PS::F64 cs_vk = coef_cs_vk * pow(r, 0.5*(1.-beta_gas)) * L_pow_eighth;  // c_s/v_K ~ r^{(1-beta)/2}

            PS::F64vec ev(-pp[i].pos.y*r_inv, pp[i].pos.x*r_inv, 0.0);
            PS::F64vec vkep = sqrt(FP_t::m_sun * r_inv) * ev;
            PS::F64 eta = 0.5 * (alpha_gas + beta_gas) * cs_vk * cs_vk;
            PS::F64vec vgas = (1.0 - eta)*vkep;

            // Single explicit evaluation at the current velocity (startup /
            // re-initialization force; no midpoint correction needed here)
            PS::F64vec agd = gasAcc(pp[i], pp[i].vel, r, r_inv, rho_gas, cs_vk, vgas);
            if (clear) pp[i].acc_gd = agd;
            else       pp[i].acc_gd += agd;
            pp[i].acc += agd;
        }
    }

    template <class Tpsys>
    void calcGasDragAndVelKick(Tpsys & pp,
                                PS::F64 time,
                                PS::F64 L = L_star,
                                bool clear=true){

        const PS::S32 n_loc = pp.getNumberOfParticleLocal();
        const PS::F64 L_pow_eighth = pow(L, 1./8.);

#pragma omp parallel for
        for(PS::S32 i=0; i<n_loc; i++){
            PS::F64 r2 = pp[i].pos.x*pp[i].pos.x + pp[i].pos.y*pp[i].pos.y;
            PS::F64 r_inv = 1./sqrt(r2);
            PS::F64 r = r2 * r_inv;
            PS::F64 rho_gas = coef_rho_gas * pow(r, -alpha_gas);
            if ( tau_gas != 0. ) rho_gas *= exp(-time / tau_gas);
            // Radial edges of the gas disk (suppress drag AND Type-I):
            // smooth tanh inner cavity, sharp outer cut
            if ( r_cav_gas > 0. )
                rho_gas *= 0.5*(1. + tanh((r - r_cav_gas)/dr_cav_gas));
            if ( r_out_gas > 0. && r > r_out_gas ) rho_gas = 0.;

            PS::F64 cs_vk = coef_cs_vk * pow(r, 0.5*(1.-beta_gas)) * L_pow_eighth;  // c_s/v_K ~ r^{(1-beta)/2}

            PS::F64vec ev(-pp[i].pos.y*r_inv, pp[i].pos.x*r_inv, 0.0);
            PS::F64vec vkep = sqrt(FP_t::m_sun * r_inv) * ev;
            PS::F64 eta = 0.5 * (alpha_gas + beta_gas) * cs_vk * cs_vk;
            PS::F64vec vgas = (1.0 - eta)*vkep;

#ifdef INDIRECT_TERM
            const PS::F64vec a_grav = pp[i].acc + FP_t::acc_indirect;
#else
            const PS::F64vec a_grav = pp[i].acc;
#endif
            const PS::F64vec agd0  = gasAcc(pp[i], pp[i].vel, r, r_inv, rho_gas, cs_vk, vgas);
            const PS::F64vec v_mid = pp[i].vel + 0.25*FP_t::dt_tree*(a_grav + agd0);
            const PS::F64vec agd   = gasAcc(pp[i], v_mid, r, r_inv, rho_gas, cs_vk, vgas);
            if (clear) pp[i].acc_gd = agd;
            else       pp[i].acc_gd += agd;
            pp[i].acc += agd;

            pp[i].velKick();
        }
    }
};

PS::F64 GasDisk::alpha_gas = 11./4.;
PS::F64 GasDisk::beta_gas  = 0.5;
PS::F64 GasDisk::f_gas     = 1.;    // 1.0 = MMSN (multiplies the Hayashi values)
PS::F64 GasDisk::tau_gas   = 0.;    // 0 = no dissipation
PS::F64 GasDisk::C_d       = 1.;
PS::F64 GasDisk::mu        = 2.34;
PS::F64 GasDisk::L_star    = 1.;    // [L_sun]
PS::F64 GasDisk::r_cav_gas  = 0.;     // [AU] 0 = no inner cavity
PS::F64 GasDisk::dr_cav_gas = 0.001;  // [AU]
PS::F64 GasDisk::r_out_gas  = 0.;     // [AU] 0 = no outer edge
PS::F64 GasDisk::m_typeI   = 3.0404e-8;   // ~0.01 Earth mass [Msun]
PS::F64 GasDisk::f_typeI   = 1.;

