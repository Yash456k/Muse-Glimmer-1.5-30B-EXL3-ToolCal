// Compile the original engine implementation and bindings as one CPU-only TU.
#include "sam.cpp"
PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
#include "sam_bc.h"
}
