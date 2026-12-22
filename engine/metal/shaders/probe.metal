kernel void probe(device uint *value [[buffer(0)]]) {
    value[0] += 1;
}
