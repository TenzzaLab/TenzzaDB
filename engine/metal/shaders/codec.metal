struct CodecPage {
    ulong srcOffset, dstOffset;
    uint bytes, expected, codec, flags;
};

inline bool codec_length(device const uchar* src, uint bytes, thread uint& pos, thread ulong& length) {
    if (length != 15) return true;
    while (pos < bytes) {
        uint extra = src[pos++];
        length += extra;
        if (extra != 255) return true;
    }
    return false;
}

kernel void decode_pages(device const CodecPage* pages [[buffer(0)]], device const uchar* input [[buffer(1)]],
                         device uchar* output [[buffer(2)]], device int* status [[buffer(3)]],
                         uint idx [[thread_position_in_grid]]) {
    CodecPage page = pages[idx];
    device const uchar* src = input + page.srcOffset;
    device uchar* dst = output + page.dstOffset;
    uint pos = 0, written = 0;
    status[idx] = -3;
    if (page.codec == 1) {
        ulong declared = 0;
        for (uint shift = 0;; shift += 7) {
            if (shift > 28 || pos == page.bytes) return;
            uint part = src[pos++];
            declared |= ulong(part & 127) << shift;
            if (part < 128) break;
        }
        if (declared > 0xFFFFFFFFul) return;
        if (declared > page.expected) { status[idx] = -4; return; }
        if (declared != page.expected) return;
    }
    while (pos < page.bytes) {
        ulong literals = 0, length = 0;
        uint distance = 0, tag = 0;
        if (!page.codec) literals = page.bytes;
        else {
            tag = src[pos++];
            if (page.codec == 2) {
                literals = tag >> 4;
                if (!codec_length(src, page.bytes, pos, literals)) return;
            } else if (!(tag & 3)) {
                literals = (tag >> 2) + 1;
                if (literals > 60) {
                    uint size = uint(literals) - 60;
                    if (size > page.bytes - pos) return;
                    literals = 1;
                    for (uint byte = 0; byte < size; ++byte) literals += ulong(src[pos++]) << (8 * byte);
                }
            } else {
                uint kind = tag & 3, size = 1u << (kind - 1);
                if (size > page.bytes - pos) return;
                length = kind == 1 ? 4 + ((tag >> 2) & 7) : 1 + (tag >> 2);
                if (kind == 1) distance = (tag & 224) << 3;
                for (uint byte = 0; byte < size; ++byte) distance |= uint(src[pos++]) << (8 * byte);
            }
        }
        if (literals > page.bytes - pos) return;
        if (literals > page.expected - written) { status[idx] = -4; return; }
        for (ulong byte = 0; byte < literals; ++byte) dst[written++] = src[pos++];
        if (page.codec == 2 && pos < page.bytes) {
            if (page.bytes - pos < 2) return;
            distance = uint(src[pos]) | (uint(src[pos + 1]) << 8);
            pos += 2;
            length = tag & 15;
            if (!codec_length(src, page.bytes, pos, length)) return;
            length += 4;
        }
        if (length && (!distance || distance > written)) return;
        if (length > page.expected - written) { status[idx] = -4; return; }
        for (ulong byte = 0; byte < length; ++byte) {
            dst[written] = dst[written - distance];
            ++written;
        }
    }
    if (written == page.expected) status[idx] = 0;
}
