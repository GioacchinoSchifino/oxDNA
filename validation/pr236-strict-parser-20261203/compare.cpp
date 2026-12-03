#include "fast_double_parser.h"
#include <cerrno>
#include <limits>
#include <string>
#include <iostream>
#include <iomanip>
#include <cstring>
#include <cstdint>
#include <exception>
#include <array>
#include <cfenv>
#include <cctype>
#include <clocale>
#ifdef PROBE_FLOAT
using number = float;
#else
using number = double;
#endif
// Only the exception class and type alias stand in for the engine in this probe.
class oxDNAException : public std::exception {
public:
 template<typename... Args> explicit oxDNAException(const char *, Args...) {}
};
namespace Utils {
#include "upstream_lexical_cast.inc"
enum class NumberParseMode { Standard, Strict };
#include "candidate_strict.inc"
#include "baseline_parse_finite.inc"
}
// Exact body of ANMModel::check_cosines from upstream, in a minimal harness.
struct ANMModel {
 static void check_cosines(const std::array<double, 4> &cosines) {
	for(auto c : cosines) {
		if(c < -1.0 || c > 1.0) {
			throw oxDNAException("Cos of Angle in Parameter File not in Valid bounds");
		}
	}
 }
};
std::uint64_t bits(double x) { std::uint64_t b; std::memcpy(&b,&x,sizeof b); return b; }
template<class F> void report(const std::string &s, F fn, bool cosine) {
 try {
  double x = fn(s);
  auto b = bits(x);
  if ((b & UINT64_C(0x7ff0000000000000)) == UINT64_C(0x7ff0000000000000)) {std::cout << "NONFINITE:" << std::hex << b << std::dec; return;}
  if(cosine) ANMModel::check_cosines({{x,0.,0.,0.}});
  std::cout << "OK:" << std::hex << std::setw(16) << std::setfill('0') << b << std::dec;
 } catch(const oxDNAException&) {std::cout << "REJECT";}
}
int main(int argc,char **argv) {
 if(argc > 1) {
  const std::string mode(argv[1]);
  int rounding=mode=="down"?FE_DOWNWARD:mode=="up"?FE_UPWARD:mode=="zero"?FE_TOWARDZERO:FE_TONEAREST;
  if(std::fesetround(rounding)) return 3;
 }
 if(argc > 2 && !std::setlocale(LC_NUMERIC,argv[2])) return 4;
 std::string line;
 while(std::getline(std::cin,line)) {
  bool cosine=line[0]=='C';
  std::string token;
  for(size_t i=2;i+1<line.size();i+=2) token.push_back(static_cast<char>(std::stoi(line.substr(i,2),nullptr,16)));
  report(token,[](const std::string &s){return Utils::parse_finite_number(s);},cosine); std::cout<<'\t';
  report(token,[](const std::string &s){return (double)Utils::lexical_cast(s);},cosine); std::cout<<'\t';
  report(token,[](const std::string &s){return Utils::lexical_cast(s,Utils::NumberParseMode::Strict);},cosine); std::cout<<'\n';
 }
}
