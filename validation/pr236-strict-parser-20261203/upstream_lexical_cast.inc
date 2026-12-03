inline number lexical_cast(const std::string &source) {
	double result;

	const char *end = fast_double_parser::parse_number(source.c_str(), &result);
	if(end == nullptr) {
		throw oxDNAException("Cannot convert '%s' to a number", source.c_str());
	}
	// the parse_number stops at the first character that is not part of the number:
	// corrupted strings containing non-numeric characters are accepted and silently truncated
	for(; *end != '\0'; end++) {
		if(!std::isspace(static_cast<unsigned char>(*end))) {
			throw oxDNAException("Cannot convert '%s' to a number", source.c_str());
		}
	}

	return result;
}
