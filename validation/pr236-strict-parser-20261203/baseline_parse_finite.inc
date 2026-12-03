double parse_finite_number(const std::string &token) {
	// only decimal numbers can be made of these characters: this rules out nan, inf and hexadecimal values
	if(token.empty() || token.find_first_not_of("0123456789+-.eE") != std::string::npos) {
		throw oxDNAException("'%s' is not a finite number", token.c_str());
	}

	errno = 0;
	char *end = nullptr;
	double value = std::strtod(token.c_str(), &end);
	if(end != token.c_str() + token.size()) {
		throw oxDNAException("'%s' is not a number", token.c_str());
	}
	// ERANGE is also set on underflow, which gives a (harmless) value close to 0
	const double max_value = (double) std::numeric_limits<number>::max();
	if((errno == ERANGE && std::fabs(value) > 1.) || value > max_value || value < -max_value) {
		throw oxDNAException("'%s' is too large", token.c_str());
	}

	return value;
}
