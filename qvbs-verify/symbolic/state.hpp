#include <cstdint>
#include <cstddef>
struct State { uint64_t a,b; bool operator==(const State&)const=default; };
struct Hash { size_t operator()(State s)const{return (s.a*11995408973635179863ULL)^(s.b*10150724397891781847ULL);}};
