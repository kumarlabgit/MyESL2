
#include "overlapping_sg_lasso_logisticr_fp32.hpp"
#include "overlapping_fp32.hpp"
#include "cblas_decl.hpp"
#include <sstream>
#include <iomanip>
#include <cstring>
#include <span>


OLSGLassoLogisticRFP32::OLSGLassoLogisticRFP32(const arma::fmat& features,
                                   const arma::frowvec& responses,
                                   const arma::mat& weights,
                                   const arma::rowvec& field,
                                   double* lambda,
                                   std::map<std::string, std::string> slep_opts,
                                   const bool intercept) :
    lambda(lambda),
    intercept(intercept)
{
  Train(features, responses, weights, slep_opts, field, intercept);
}


OLSGLassoLogisticRFP32::OLSGLassoLogisticRFP32(const arma::fmat& features,
                                   const arma::frowvec& responses,
                                   const arma::mat& weights,
                                   const arma::rowvec& field,
                                   double* lambda,
                                   std::map<std::string, std::string> slep_opts,
                                   const arma::rowvec& xval_idxs,
                                   int xval_id,
                                   const bool intercept) :
    lambda(lambda),
    intercept(intercept)
{
  //subset features and responses according to xval_id and xval_idxs
  arma::uvec indices = arma::find(xval_idxs != xval_id);
  Train(features.cols(indices), responses.elem(indices).t(), weights, slep_opts, field, intercept);
}


void OLSGLassoLogisticRFP32::writeModelToXMLStream(std::ofstream& XMLFile)
{
  int i_level = 0;
  //std::string XMLString = "";
  XMLFile << std::string(i_level * 8, ' ') + "<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\" ?>" + "\n";
  XMLFile << std::string(i_level * 8, ' ') + "<model>" + "\n";
  i_level++;
  XMLFile << std::string(i_level * 8, ' ') + "<parameters>" + "\n";
  i_level++;
  XMLFile << std::string(i_level * 8, ' ') + "<n_rows>" + std::to_string(this->parameters.n_cols) + "</n_rows>" + "\n";
  XMLFile << std::string(i_level * 8, ' ') + "<n_cols>" + std::to_string(this->parameters.n_rows) + "</n_cols>" + "\n";
  XMLFile << std::string(i_level * 8, ' ') + "<n_elem>" + std::to_string(this->parameters.n_elem) + "</n_elem>" + "\n";
  //for(int i=0; i<this->parameters.n_cols; i++)
  for(int i=0; i<this->parameters.n_elem; i++)
  {
    std::ostringstream streamObj;
    streamObj << std::setprecision(17) << std::scientific << this->parameters(i);
    XMLFile << std::string(i_level * 8, ' ') + "<item>" + streamObj.str() + "</item>" + "\n";
  }
  i_level--;
  XMLFile << std::string(i_level * 8, ' ') + "</parameters>" + "\n";
  XMLFile << std::string(i_level * 8, ' ') + "<lambda1>" + std::to_string(this->lambda[0]) + "</lambda1>" + "\n";
  XMLFile << std::string(i_level * 8, ' ') + "<lambda2>" + std::to_string(this->lambda[1]) + "</lambda2>" + "\n";
  XMLFile << std::string(i_level * 8, ' ') + "<intercept_value>" + std::to_string(this->intercept_value) + "</intercept_value>" + "\n";
  i_level--;
  XMLFile << std::string(i_level * 8, ' ') + "</model>" + "\n";

}

void OLSGLassoLogisticRFP32::writeSparseMappedWeightsToStream(std::ofstream& MappedWeightsFile, std::ifstream& FeatureMap)
{
  /*
  int i_level = 0;
  //std::string XMLString = "";
  XMLFile << std::string(i_level * 8, ' ') + "<?xml version=\"1.0\" encoding=\"UTF-8\" standalone=\"yes\" ?>" + "\n";
  XMLFile << std::string(i_level * 8, ' ') + "<model>" + "\n";
  i_level++;
  XMLFile << std::string(i_level * 8, ' ') + "<parameters>" + "\n";
  i_level++;
  XMLFile << std::string(i_level * 8, ' ') + "<n_rows>" + std::to_string(this->parameters.n_cols) + "</n_rows>" + "\n";
  XMLFile << std::string(i_level * 8, ' ') + "<n_cols>" + std::to_string(this->parameters.n_rows) + "</n_cols>" + "\n";
  XMLFile << std::string(i_level * 8, ' ') + "<n_elem>" + std::to_string(this->parameters.n_elem) + "</n_elem>" + "\n";
  */
  std::string line;
  std::getline(FeatureMap, line);
  //for(int i=0; i<this->parameters.n_cols; i++)
  for(int i=0; i<this->parameters.n_elem; i++)
  {
    std::getline(FeatureMap, line);
    if (this->parameters(i) == 0.0)
    {
	  continue;
    }
    std::istringstream iss(line);
    std::string feature_label;
    std::getline(iss, feature_label, '\t');
    std::getline(iss, feature_label, '\t');
    std::ostringstream streamObj;
    streamObj << std::setprecision(17) << std::scientific << this->parameters(i);
    MappedWeightsFile << feature_label + "	" + streamObj.str() + "\n";
  }
  MappedWeightsFile << "Intercept	" + std::to_string(this->intercept_value) + "\n";
  FeatureMap.clear();
  FeatureMap.seekg(0);
}


arma::fvec& OLSGLassoLogisticRFP32::Train(const arma::fmat& features,
                               const arma::frowvec& responses,
                               const arma::mat& weights,
                               std::map<std::string, std::string> slep_opts,
                               const arma::rowvec& field,
                               const bool intercept)
{
  this->intercept = intercept;
  auto trim = [](std::string& s)
  {
     size_t p = s.find_first_not_of(" \t\r\n");
     s.erase(0, p);

     p = s.find_last_not_of(" \t\r\n");
     if (std::string::npos != p)
        s.erase(p+1);
  };

  //Set all optional parameters to defaults
  int opts_maxIter = 100;
  int opts_init = 2;
  int opts_tFlag = 5;
  int opts_nFlag = 0;
  int opts_rFlag = 1;
  int opts_mFlag = 0;
  double opts_tol = 0.0001;
  int opts_disableEC = 0;
  arma::fmat opts_ind = arma::conv_to<arma::fmat>::from(weights);
  opts_ind.cols(0,1) = opts_ind.cols(0,1) - 1;
  arma::frowvec opts_field = arma::conv_to<arma::frowvec>::from(field) - 1.0f;

  //Set overlapping specific parameters to defaults
  int opts_maxIter2 = 100;
  double opts_tol2 = 0.0001;
  int opts_flag2 = 2;
  //Overwrite default options with those found in slep_opts file.
  if ( slep_opts.find("maxIter") != slep_opts.end() ) {
	opts_maxIter = std::stoi(slep_opts["maxIter"]);
  }
  int opts_rStartNum = opts_maxIter;
  if ( slep_opts.find("init") != slep_opts.end() ) {
	opts_init = std::stoi(slep_opts["init"]);
  }
  if ( slep_opts.find("tFlag") != slep_opts.end() ) {
	opts_tFlag = std::stoi(slep_opts["tFlag"]);
  }
  if ( slep_opts.find("nFlag") != slep_opts.end() ) {
	opts_nFlag = std::stoi(slep_opts["nFlag"]);
  }
  if ( slep_opts.find("rFlag") != slep_opts.end() ) {
	opts_rFlag = std::stoi(slep_opts["rFlag"]);
  }
  if ( slep_opts.find("mFlag") != slep_opts.end() ) {
	opts_mFlag = std::stoi(slep_opts["mFlag"]);
  }
  if ( slep_opts.find("tol") != slep_opts.end() ) {
	opts_tol = std::stod(slep_opts["tol"]);
  }
  if ( slep_opts.find("tol2") != slep_opts.end() ) {
	opts_tol2 = std::stod(slep_opts["tol2"]);
  }
  if ( slep_opts.find("maxIter2") != slep_opts.end() ) {
	opts_maxIter2 = std::stoi(slep_opts["maxIter2"]);
  }
  if ( slep_opts.find("flag2") != slep_opts.end() ) {
	opts_flag2 = std::stoi(slep_opts["flag2"]);
  }
  if ( slep_opts.find("disableEC") != slep_opts.end() ) {
	opts_disableEC = std::stoi(slep_opts["disableEC"]);
  }
  std::string line;
  if ( slep_opts.find("nu") != slep_opts.end() ) {
        std::vector<float> opts_nu;
        std::ifstream nuFile (slep_opts["nu"]);
        if (nuFile.is_open())
        {
          while (getline(nuFile, line))
          {
            trim(line);
            opts_nu.push_back(std::stod(line));
          }
        }
  }
  if ( slep_opts.find("mu") != slep_opts.end() ) {
        std::vector<float> opts_mu;
        std::ifstream muFile (slep_opts["mu"]);
        if (muFile.is_open())
        {
          while (getline(muFile, line))
          {
            trim(line);
            opts_mu.push_back(std::stod(line));
          }
        }
  }
  std::vector<float> opts_sWeight;
  if ( slep_opts.find("sWeight") != slep_opts.end() ) {
        std::ifstream sWeightFile (slep_opts["sWeight"]);
        if (sWeightFile.is_open())
        {
          while (getline(sWeightFile, line))
          {
            trim(line);
            opts_sWeight.push_back(std::stod(line));
          }
        }
  }

  const arma::fmat& A = features;
  const size_t m = A.n_rows;
  const size_t n = A.n_cols;

  int groupNum = opts_ind.n_rows;

  // Flatten weights for computeLambda2Max_flat (1-based indices, double from original weights)
  std::vector<double> weights_flat(groupNum * 3);
  for (int r = 0; r < groupNum; ++r) {
      weights_flat[r * 3 + 0] = weights(r, 0);
      weights_flat[r * 3 + 1] = weights(r, 1);
      weights_flat[r * 3 + 2] = weights(r, 2);
  }

  // ── Native flat-array implementation (float) ──────────────────────────────────
  const float* A_ptr = A.memptr();
  const int M_int = static_cast<int>(m);
  const int N_int = static_cast<int>(n);

  auto matvec = [&](const float* x_in, float* out) {
    cblas_sgemv(MYESL_CBLAS_COL_MAJOR, MYESL_CBLAS_NO_TRANS,
                M_int, N_int, 1.0f, A_ptr, M_int,
                x_in, 1, 0.0f, out, 1);
  };

  auto matvec_t = [&](const float* b_in, float* out) {
    cblas_sgemv(MYESL_CBLAS_COL_MAJOR, MYESL_CBLAS_TRANS,
                M_int, N_int, 1.0f, A_ptr, M_int,
                b_in, 1, 0.0f, out, 1);
  };

  auto dotf = [](const float* a, const float* b, size_t len) -> double {
    double sum = 0;
    for (size_t i = 0; i < len; i++) sum += (double)a[i] * b[i];
    return sum;
  };

  // Convert responses to flat array
  std::vector<float> y(m);
  for (size_t i = 0; i < m; i++) y[i] = responses(i);

  double* z = this->Lambda();
  double lambda1 = z[0];
  double lambda2 = z[1];
  double lambda2_max;

  float *gap;
  gap = (float*) malloc(sizeof(float));
  float penalty2 [5];

  if (lambda1<0 || lambda2<0)
  {
	throw std::invalid_argument("\n z should be nonnegative!\n");
  }

  if(opts_ind.n_cols != 3)
  {
	throw std::invalid_argument("\n Check opts_ind, expected 3 cols\n");
  }

  std::vector<float> Y(opts_field.n_cols, 0.0f);

  // Build p_flag / not_p_flag index vectors
  std::vector<size_t> p_flag, not_p_flag;
  for (size_t i = 0; i < m; i++) {
    if (y[i] == 1.0f) p_flag.push_back(i);
    else not_p_flag.push_back(i);
  }

  // Sample weights
  std::vector<float> sample_weights(m);
  double m1, m2;
  if (opts_sWeight.size() == 2)
  {
    std::cout << "Using sample weights of " << opts_sWeight[0] << "(positive) and " << opts_sWeight[1] << "(negative)" << std::endl;
    m1 = p_flag.size() * opts_sWeight[0];
    m2 = not_p_flag.size() * opts_sWeight[1];
    for (auto i : p_flag) sample_weights[i] = opts_sWeight[0] / (m1 + m2);
    for (auto i : not_p_flag) sample_weights[i] = opts_sWeight[1] / (m1 + m2);
  } else if (opts_sWeight.size() != 0) {
    std::cout << "Invalid sample weights specified, defaulting to unweighted samples." << std::endl;
    std::fill(sample_weights.begin(), sample_weights.end(), 1.0f/m);
  } else {
    std::fill(sample_weights.begin(), sample_weights.end(), 1.0f/m);
  }

  int rsL2 = 0;

  // m1 = sum(sample_weights[p_flag]) / sum(sample_weights)
  double sw_p_sum = 0, sw_total = 0;
  for (auto i : p_flag) sw_p_sum += sample_weights[i];
  for (size_t i = 0; i < m; i++) sw_total += sample_weights[i];
  m1 = sw_p_sum / sw_total;
  m2 = 1 - m1;

  // weighty = sample_weights % y
  std::vector<float> weighty(m);
  for (size_t i = 0; i < m; i++) weighty[i] = sample_weights[i] * y[i];

  bool estimate_l2 = false;

  if (opts_rFlag == 0)
  {
	  // lambda = z; (unused)
  } else {
	 if (lambda1<0 || lambda1>1 || lambda2<0 || lambda2>1)
	 {
		throw std::invalid_argument("\n opts.rFlag=1, so z should be in [0,1]\n");
	 }

	 // b(p_flag) = m2, b(not_p_flag) = -m1, then b = b % sample_weights
	 std::vector<float> b_init(m);
	 for (auto i : p_flag) b_init[i] = m2 * sample_weights[i];
	 for (auto i : not_p_flag) b_init[i] = -m1 * sample_weights[i];

	 // ATb = A^T * b_init
	 std::vector<float> ATb(n);
	 matvec_t(b_init.data(), ATb.data());

	 std::vector<float> temp(n);
	 double lambda1_max = 0;
	 for (size_t j = 0; j < n; j++) {
	   temp[j] = std::abs(ATb[j]);
	   if (temp[j] > lambda1_max) lambda1_max = temp[j];
	 }

	 lambda1 = lambda1 * lambda1_max;
	 std::cout << "lambda1_max: " << lambda1_max << " lambda1: " << lambda1 << std::endl;

	 for (size_t j = 0; j < n; j++) {
	   temp[j] = std::max(temp[j] - (float)lambda1, 0.0f);
	 }

	 if (n == field.n_cols)
	 {
		lambda2_max = computeLambda2Max_flat(temp.data(), n, weights_flat.data(), groupNum);
	 }
	 else
	 {
		 lambda2_max = 1;
		 std::cout << "Could not compute Lambda2 max, attempting to estimate instead..." << std::endl;
		 estimate_l2 = true;
	 }
  }

  // Initial state. x is the parameters member itself, so no final copy is needed.
  parameters.zeros(n);
  std::span<float> x(parameters.memptr(), n);
  std::vector<float> Ax(m, 0.0f);
  double c = std::log(m1/m2);

  int bFlag = 0;
  double L = (1.0/m) + rsL2;

  // xxp holds x - xp, except between the save before the line search and the
  // difference update after it, where it holds xp (the previous x) instead.
  std::vector<float> Axp(m, 0.0f);
  std::vector<float> xxp(n, 0.0f);
  double cp = c;   double ccp = 0;

  double alphap = 0;   double alpha = 1;

  double beta, sc, gc, fun_s, fun_x, l_sum, r_sum;
  std::vector<float> s(n), b(m);
  std::vector<float> aa(m), bb(m), prob(m);
  std::vector<float> As_pre(m), g_pre(n);
  std::vector<double> ValueL(opts_maxIter);
  std::vector<double> funVal(opts_maxIter);

  opts_ind = opts_ind.t();

  for (int iterStep = 0; iterStep < opts_maxIter; iterStep++)
  {
    beta = (alphap - 1)/alpha;
    for (size_t i = 0; i < n; i++) s[i] = x[i] + xxp[i] * beta;
    sc = c + (beta * ccp);

    // As_pre = Ax + (Ax - Axp) * beta
    for (size_t i = 0; i < m; i++) As_pre[i] = Ax[i] + (Ax[i] - Axp[i]) * beta;

    // aa = -y % (As_pre + sc)
    for (size_t i = 0; i < m; i++) aa[i] = -y[i] * (As_pre[i] + (float)sc);

    // bb = max(aa, 0)
    for (size_t i = 0; i < m; i++) bb[i] = std::max(aa[i], 0.0f);

    // fun_s = sample_weights^T * (log(exp(-bb) + exp(aa-bb)) + bb) + rsL2/2 * s^T * s
    fun_s = 0;
    for (size_t i = 0; i < m; i++) {
      fun_s += sample_weights[i] * (std::log(std::exp(-bb[i]) + std::exp(aa[i] - bb[i])) + bb[i]);
    }
    fun_s += rsL2 / 2.0 * dotf(s.data(), s.data(), n);

    // prob = 1 / (1 + exp(aa))
    for (size_t i = 0; i < m; i++) prob[i] = 1.0f / (1.0f + std::exp(aa[i]));

    // b = -weighty % (1 - prob)
    for (size_t i = 0; i < m; i++) b[i] = -weighty[i] * (1.0f - prob[i]);

    // gc = sum(b)
    gc = 0;
    for (size_t i = 0; i < m; i++) gc += b[i];

    // g_pre = A^T * b + rsL2 * s
    matvec_t(b.data(), g_pre.data());
    for (size_t j = 0; j < n; j++) g_pre[j] += rsL2 * s[j];

    // Save (s has already consumed the old x - xp, so xxp is free to hold xp)
    std::memcpy(xxp.data(), x.data(), n * sizeof(float));
    std::memcpy(Axp.data(), Ax.data(), m * sizeof(float));
    cp = c;

	if (iterStep == 0)
	{
	  if (estimate_l2)
	  {
		  // overlapping() reads its input only before it first writes x, so the
		  // input is rebuilt in x before each probe (same expression, same values).
		  double l2_target, l2_low = 0, l2_high = 1;
		  for(int i = 1; i <= 100; i = i + 1)
		  {
			for (size_t j = 0; j < n; j++) x[j] = s[j] - g_pre[j] / L;
			overlapping(x.data(), gap, penalty2, x.data(), n, groupNum, (float)(lambda1/L), (float)(l2_high/L), opts_ind.memptr(), opts_field.memptr(), Y.data(), opts_maxIter2, opts_flag2, opts_tol2);
			float max_abs_x = 0;
			for (size_t j = 0; j < (size_t)n; j++) { float ax = std::abs(x[j]); if (ax > max_abs_x) max_abs_x = ax; }
			if (max_abs_x == 0)
			{
				std::fill(x.begin(), x.end(), 0.0f);
				std::cout << "Lambda2 High set to " << l2_high << std::endl;
				break;
			} else {
				std::fill(x.begin(), x.end(), 0.0f);
				l2_high = l2_high * 2;
			}
		  }
		  for(int i = 1; i <= 100; i = i + 1)
		  {
			l2_target = (l2_high + l2_low) / 2.0;
			for (size_t j = 0; j < n; j++) x[j] = s[j] - g_pre[j] / L;
			overlapping(x.data(), gap, penalty2, x.data(), n, groupNum, (float)(lambda1/L), (float)(l2_target/L), opts_ind.memptr(), opts_field.memptr(), Y.data(), opts_maxIter2, opts_flag2, opts_tol2);
			float max_abs_x = 0;
			for (size_t j = 0; j < (size_t)n; j++) { float ax = std::abs(x[j]); if (ax > max_abs_x) max_abs_x = ax; }
			if (max_abs_x == 0)
			{
				l2_high = l2_target;
			} else {
				l2_low = l2_target;
			}
			std::fill(x.begin(), x.end(), 0.0f);
			if (l2_high - l2_low < 0.0001)
			{
				lambda2_max = l2_high;
				std::cout << "Lambda2 Max set to " << l2_high << std::endl;
				break;
			}
		  }
	  }

	  if (opts_rFlag != 0)
	  {
		  lambda2 = lambda2 * lambda2_max;
		  std::cout << "Lambda2 set to " << lambda2 << std::endl;
	  }
	}
    int firstFlag = 1;

    // Line search
    while (true)
    {
      double invL = 1.0 / L;
      // The proximal input is formed in x itself: overlapping() reads it only
      // before it first writes x.
      for (size_t i = 0; i < n; i++) x[i] = s[i] - g_pre[i] * invL;
      c = sc - gc * invL;

      overlapping(x.data(), gap, penalty2, x.data(), n, groupNum, (float)(lambda1/L), (float)(lambda2/L), opts_ind.memptr(), opts_field.memptr(), Y.data(), opts_maxIter2, opts_flag2, opts_tol2);

      // ||x - s||^2 and <x - s, g_pre> in one pass, without storing x - s
      double xs_sq = 0, xs_g = 0;
      for (size_t i = 0; i < n; i++) {
        const float d = x[i] - s[i];
        xs_sq += (double)d * d;
        xs_g += (double)d * g_pre[i];
      }

      // Ax = A * x
      matvec(x.data(), Ax.data());

      // aa = -y % (Ax + c)
      for (size_t i = 0; i < m; i++) aa[i] = -y[i] * (Ax[i] + (float)c);

      // bb = max(aa, 0)
      for (size_t i = 0; i < m; i++) bb[i] = std::max(aa[i], 0.0f);

      // fun_x = sample_weights^T * (log(exp(-bb) + exp(aa-bb)) + bb) + rsL2/2 * x^T * x
      fun_x = 0;
      for (size_t i = 0; i < m; i++) {
        fun_x += sample_weights[i] * (std::log(std::exp(-bb[i]) + std::exp(aa[i] - bb[i])) + bb[i]);
      }
      fun_x += rsL2 / 2.0 * dotf(x.data(), x.data(), n);

      r_sum = (xs_sq + std::pow(c - sc, 2)) / 2.0;
      l_sum = fun_x - fun_s - xs_g - (c - sc) * gc;

      if (r_sum <= std::pow(0.1, 20))
      {
	     bFlag = 1;
	     break;
	  }

	  if ((opts_disableEC==0 && (l_sum < r_sum * L || std::abs(l_sum - (r_sum * L)) < std::pow(0.1, 12)) || opts_disableEC==1 && l_sum <= r_sum * L))
	  {
	     break;
	  } else {
	     L = std::max(2*L, l_sum/r_sum);
	  }
    }

    alphap = alpha;   alpha = (1 + std::pow(4 * alpha * alpha + 1.0, 0.5))/2.0;
    ValueL[iterStep] = L;

    // xxp still holds xp here; the tFlag 4 test needs its norm.
    double norm_xp = 0, norm_xxp;
    if (opts_tFlag == 4) norm_xp = std::sqrt(dotf(xxp.data(), xxp.data(), n));

    // xxp = x - xp;  ccp = c - cp
    for (size_t i = 0; i < n; i++) xxp[i] = x[i] - xxp[i];
    ccp = c - cp;

    // funVal = fun_x + lambda1 * ||x||_1
    double l1_norm = 0;
    for (size_t j = 0; j < n; j++) l1_norm += std::abs(x[j]);
    funVal[iterStep] = fun_x + lambda1 * l1_norm;

    if (bFlag) {break;}

    switch (opts_tFlag)
    {
	  case 0:
        if (iterStep >=1)
        {
	      if (std::abs(funVal[iterStep] - funVal[iterStep - 1]) <= opts_tol * funVal[iterStep - 1])
	      {
	        bFlag = 1;
	      }
	    }
	    break;
	  case 1:
	    if (iterStep >=1)
	    {
		  if (std::abs(funVal[iterStep] - funVal[iterStep - 1]) <= opts_tol * funVal[iterStep - 1])
	      {
			bFlag = 1;
	      }
		}
		break;
	  case 2:
	    if (funVal[iterStep] <= opts_tol)
	    {
		  bFlag = 1;
	    }
	    break;
	  case 3:
	    norm_xxp = std::sqrt(dotf(xxp.data(), xxp.data(), n));
	    if (norm_xxp <= opts_tol)
	    {
		  bFlag = 1;
	    }
	    break;
	  case 4:
	    norm_xxp = std::sqrt(dotf(xxp.data(), xxp.data(), n));
	    if (norm_xxp <= opts_tol * std::max(norm_xp, 1.0))
	    {
		  bFlag = 1;
	    }
	    break;
	  case 5:
        if (iterStep >= opts_maxIter)
        {
          bFlag = 1;
        }
        break;
    }
    if (bFlag) {break;}

	if ((iterStep + 1) % opts_rStartNum == 0)
	{
	  alphap = 0;   alpha = 1;
	  std::memcpy(Axp.data(), Ax.data(), m * sizeof(float));
	  std::fill(xxp.begin(), xxp.end(), 0.0f);
	  L = L/2;
	}
  }

  std::cout << "Intercept: " << c << std::endl;
  this->intercept_value = c;

  free(gap);

  this->nz_gene_count = countNonZeroGenes(parameters, weights, opts_field);

  return parameters;
}


double OLSGLassoLogisticRFP32::computeLambda2Max_flat(const float* x, int n,
                                              const double* ind, int nodes) const
{
    int i, j;
    double twoNorm;
    double lambda2_max = 0;

    for(i=0;i < nodes; i++){
        twoNorm=0;
        for(j=(int) ind[3*i]-1;j< (int) ind[3*i+1];j++)
            twoNorm += x[j] * x[j];
        twoNorm=sqrt(twoNorm);
        twoNorm=twoNorm/ind[3*i+2];
        if (twoNorm > lambda2_max)
            lambda2_max=twoNorm;
    }

    return lambda2_max;
}
