double lexical_cast(const std::string &token, NumberParseMode mode) {
	if(mode == NumberParseMode::Standard) {
		return lexical_cast(token);
	}

	// only decimal numbers can be made of these characters: this rules out nan, inf and hexadecimal values
	if(token.empty() || token.find_first_not_of("0123456789+-.eE") != std::string::npos) {
		throw oxDNAException("'%s' is not a finite number", token.c_str());
	}

	// Reuse the parser's C-locale conversion path: its JSON grammar rejects decimal
	// spellings already accepted in parameter files, such as +1, .5, 1. and 001.
	errno = 0;
	double value = 0.;
	const char *end = fast_double_parser::parse_float_strtod(token.c_str(), &value);
	const int conversion_errno = errno;
	if(end != nullptr && end != token.c_str() + token.size()) {
		throw oxDNAException("'%s' is not a number", token.c_str());
	}

	// The parser's isfinite check can be optimized away by -ffast-math. Inspect
	// the exponent bits instead, before checking range or narrowing to number.
	std::uint64_t bits;
	static_assert(sizeof(bits) == sizeof(value) && std::numeric_limits<double>::is_iec559
			&& std::numeric_limits<double>::digits == 53, "IEEE-754 binary64 double required");
	std::memcpy(&bits, &value, sizeof(value));
	const double max_value = (double) std::numeric_limits<number>::max();
	// Directed rounding can produce a finite maximum on overflow; ERANGE also
	// covers underflow, which remains accepted when the value is close to zero.
	if((bits & UINT64_C(0x7ff0000000000000)) == UINT64_C(0x7ff0000000000000)
			|| (conversion_errno == ERANGE && std::fabs(value) > 1.)
			|| value > max_value || value < -max_value) {
		throw oxDNAException("'%s' is too large", token.c_str());
	}
	if(end == nullptr) {
		throw oxDNAException("'%s' is not a number", token.c_str());
	}

	// Preserve underflow and double precision until the caller chooses to narrow.
	return value;
}
