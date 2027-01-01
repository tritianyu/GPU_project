#pragma once
namespace pf {
// Shared by the CPU pattern builder and the CUDA QR dispatcher.
inline constexpr int maxTileRows = 64, maxTileCols = 32;
inline bool fitsTile(int rows, int cols) {
    return rows <= maxTileRows && cols <= maxTileCols;
}
// All indices 0-based. One record for a bus block, compactly packed layouts.
struct Tile {
 int p, q, d, q1;    // iff q>q1, old columns first
 int row, gather, ngather, slot; // offsets into rows, entries, slots
 int target0, target1; // local row of one(s) in D; -1 if absent
 int extra, count; // new columns for initial screen (empty if ineligible)
 int residual; // offset in optional packed residual (p*d, column major)
};
struct Entry {int row, col, csr;}; // local row and col, global CSR value offset
}
