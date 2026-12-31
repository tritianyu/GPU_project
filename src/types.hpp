#pragma once
#include <vector>
namespace pf {
using Vec=std::vector<double>;
struct CSR {
    int n = 0;
    std::vector<int> ptr, col;
    Vec val;
};
}
