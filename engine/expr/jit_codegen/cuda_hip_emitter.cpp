#include "cuda_hip_emitter.hpp"
#include "expr/expr_row_errors.hpp"

#include <cstdio>

namespace tenzza::jit {
namespace {

using std::string;
using std::to_string;

constexpr char core[] = R"rtc(
namespace stage {
using uint64_t = unsigned long long;
using uint32_t = unsigned int;
using Int = long long;
using Word = uint64_t;
using Byte = unsigned char;
struct Inputs { const void* data[64]; const uint64_t* valid[64]; };
using Wide = __int128;
using Bits = unsigned __int128;
template<class Type> struct Cell { Type value; bool valid, failed; };
template<class Type> __device__ Cell<Type> good(Type value) { return {value,true,false}; }
template<class Type> __device__ Cell<Type> missing(bool failed=false) { return {Type{},false,failed}; }
template<class Type> __device__ Cell<Type> depend(Cell<Type> result,bool failed) { result.failed |= failed; return result; }
struct WideRaw { Word lo; Int hi; };
template<class Type> __device__ Cell<Type> load(const void* data,const Word* mask,Word row) {
    if(mask && !(mask[row/64] & (1ULL<<(row%64)))) return missing<Type>();
    if constexpr(sizeof(Type)==16) {
        const WideRaw w=((const WideRaw*)data)[row];
        return good(Wide((Bits(Word(w.hi))<<64) | Bits(w.lo)));
    } else {
        return good(((const Type*)data)[row]);
    }
}
__device__ void storeWide(void* output,Word row,Wide value) {
    const Bits bits=Bits(value);
    ((WideRaw*)output)[row]={Word(bits),Int(bits>>64)};
}
__device__ Cell<Byte> boolean(Cell<Byte> input) { input.value = input.value!=0; return input; }
__device__ Cell<Byte> predicate(Byte raw) { return {Byte(raw==1),raw<2,false}; }
__device__ double asDouble(Word bits) { union { Word raw; double real; } data={bits}; return data.real; }
__device__ float asFloat(Word bits) { union { uint32_t raw; float real; } data={uint32_t(bits)}; return bits>>32 ? float(asDouble(bits)):data.real; }
template<class Type> __device__ int compare(Type lhs,Type rhs) {
    if(lhs!=lhs) return rhs!=rhs ? 0:1;
    return rhs!=rhs ? -1:(lhs>rhs)-(lhs<rhs);
}
template<class Type> __device__ Type canonical(Type value) {
    if(value!=value) return sizeof(Type)==4 ? Type(asFloat(0x7fc00000u)):Type(asDouble(0x7ff8000000000000ULL));
    return value;
}
template<class Type> __device__ constexpr Word upper() { return ~0ULL >> (64-8*sizeof(Type)+(Type(-1)<0)); }
template<class Type> __device__ constexpr Int lower() { return Type(-1)<0 ? -Int(upper<Type>())-1:0; }
__device__ Word magnitude(Int value) { return value<0 ? 0ULL-Word(value):Word(value); }
__device__ Int power10(int count) { Int scale=1; while(count-->0) scale*=10; return scale; }
)rtc";

constexpr char integers[] = R"rtc(
template<class Type> __device__ Cell<Type> arithmetic(int op,Type lhs,Type rhs) {
    constexpr Word high=upper<Type>(); constexpr Int low=lower<Type>();
    Word left=Word(lhs),right=Word(rhs);
    if(op==6 || op==27 || op==28) {
        if(!rhs) return missing<Type>();
        if(low<0 && lhs==Type(low) && rhs==Type(-1)) return op==28 ? good(Type(0)):missing<Type>(true);
        return good(Type(op==28 ? lhs%rhs:lhs/rhs));
    }
    bool overflow=false;
    if constexpr(Type(-1)<0) {
        if(op==3) overflow=rhs<0 ? lhs<low-rhs : lhs>Int(high)-rhs;
        if(op==4) overflow=rhs<0 ? lhs>Int(high)+rhs : lhs<low+rhs;
        if(op==5) overflow=rhs && magnitude(lhs)>(high+((lhs<0)!=(rhs<0)))/magnitude(rhs);
    } else {
        overflow=op==3 ? left>high-right : op==4 ? left<right : right && left>high/right;
    }
    return overflow ? missing<Type>(true):good(Type(op==3 ? left+right : op==4 ? left-right : left*right));
}
)rtc";

constexpr char casts[] = R"rtc(
template<class Dest,class Src> __device__ Cell<Dest> convert(Src value,bool strict) {
    if constexpr(Dest(0.5)!=0) {
        Dest result=Dest(value);
        if(isfinite(double(value)) && !isfinite(double(result))) return missing<Dest>(strict);
        return good(result);
    } else {
        constexpr Int low=lower<Dest>(); constexpr Word high=upper<Dest>();
        if constexpr(Src(0.5)!=0) {
            double real=double(value),limit=double(high)+1.0;
            if(!(real>=double(low) && real<limit)) return missing<Dest>(strict);
            double rounded=nearbyint(real);
            return good(rounded==limit ? Dest(low):Dest(rounded));
        } else {
            if(value<0 ? Int(value)<low : Word(value)>high) return missing<Dest>(strict);
            return good(Dest(value));
        }
    }
}
)rtc";

constexpr char rounding[] = R"rtc(
template<class Type> __device__ Type roundedValue(Type value,Int digits) {
    if constexpr(Type(0.5)!=0) {
        double real=double(value),factor=pow(10.0,fabs(double(digits)));
        double result=digits<0 ? round(real/factor)*factor : round(real*factor)/factor;
        return isfinite(result) ? Type(result):(digits<0 ? Type(0):value);
    } else {
        if(digits>=0 || Type(-1)>0) return value;
        if(digits<=-19) return 0;
        Int factor=power10(int(-digits)),adjust=(value<0 ? -factor:factor)/2;
        return Type(Word(Int(Word(value)+Word(adjust))/factor)*Word(factor));
    }
}
)rtc";

constexpr char decimal[] = R"rtc(
constexpr Bits signBit=Bits(1)<<127;
__device__ Bits absoluteWide(Wide value) { return value<0 ? Bits(0)-Bits(value):Bits(value); }
__device__ Bits factor10(int count) { Bits scale=1; while(count-->0) scale*=10; return scale; }
__device__ Bits divModBits(Bits num,Bits den,Bits& rem) {
    if(((num | den)>>64)==0) {
        const Word n64=Word(num),d64=Word(den);
        rem=Bits(n64%d64);
        return Bits(n64/d64);
    }
    Bits q=0,r=0;
    for(int bit=127;bit>=0;--bit) {
        r=(r<<1) | ((num>>bit) & Bits(1));
        if(r>=den) { r-=den; q|=(Bits(1)<<bit); }
    }
    rem=r;
    return q;
}
__device__ Bits divBits(Bits num,Bits den) { Bits rem=0; return divModBits(num,den,rem); }
template<class Dest> __device__ Cell<Dest> narrow(Wide value) {
    if constexpr(sizeof(Dest)<16) {
        if(value<lower<Dest>() || value>Wide(upper<Dest>())) return missing<Dest>(true);
    }
    return good(Dest(value));
}
template<class Dest> __device__ Cell<Dest> fixed(int op,Wide lhs,Wide rhs,int width,int shift) {
    Bits left=absoluteWide(lhs),right=absoluteWide(rhs),result=0;
    bool negative=(lhs<0)!=(rhs<0);
    if(op==3 || op==4) {
        result=op==3 ? Bits(lhs)+Bits(rhs):Bits(lhs)-Bits(rhs);
        if(negative==(op==4) && (Wide(result)<0)!=(lhs<0)) return missing<Dest>(true);
    } else if(op==5) {
        if(right && left>divBits(signBit-1+negative,right)) return missing<Dest>(true);
        result=negative ? Bits(0)-left*right:left*right;
    } else {
        if(!right) return missing<Dest>();
        if(shift>0) {
            if(left && (shift>38 || left>divBits(signBit-1,factor10(shift)))) return missing<Dest>(true);
            if(left) left*=factor10(shift);
        } else if(shift<0) {
            if(shift < -38 || right>divBits(signBit-1,factor10(-shift))) return good(Dest(0));
            right*=factor10(-shift);
        }
        Bits quotient=divBits(left,right);
        if(quotient>signBit-1+negative) return missing<Dest>(true);
        result=negative ? Bits(0)-quotient:quotient;
    }
    if(width && absoluteWide(Wide(result))>=factor10(width)) return missing<Dest>(true);
    return narrow<Dest>(Wide(result));
}
template<class Dest> __device__ Cell<Dest> quantize(Wide value,Int digits,int width,unsigned scale,unsigned encoded,bool nearest) {
    constexpr unsigned places=sizeof(Dest)==16 ? 38:18;
    unsigned target=encoded ? encoded-1 : digits<=0 ? 0 : digits>=scale ? scale:unsigned(digits);
    if(scale>places || target>places) return missing<Dest>(true);
    if(digits<0 && digits<=Int(scale)-width) return good(Dest(0));
    int kept=digits>scale ? int(scale):int(digits),drop=int(scale)-kept;
    if(drop>int(places)) return good(Dest(0));
    const bool neg=value<0;
    Bits dv=factor10(drop),rem=0;
    Bits q=divModBits(absoluteWide(value),dv,rem);
    if(nearest && drop && rem>=(dv>>1)) q+=1;
    Wide result=neg ? Wide(Bits(0)-q):Wide(q);
    int shift=int(target)-kept;
    if(shift>0 && result) {
        if(shift>int(places)) return missing<Dest>(true);
        return fixed<Dest>(5,result,Wide(factor10(shift)),0,0);
    } else if(shift<0) {
        const bool rneg=result<0;
        Bits rq=divBits(absoluteWide(result),factor10(-shift));
        result=rneg ? Wide(Bits(0)-rq):Wide(rq);
    }
    return narrow<Dest>(result);
}
)rtc";

constexpr char calendar[] = R"rtc(
constexpr Int dayUnit=86400000000LL, timeMax=9223372036854775807LL, dateMax=2147483647LL;
__device__ Int divideDown(Int value,Int unit) { return value/unit-(value%unit<0); }
__device__ Int positiveMod(Int value,Int unit) { Int rem=value%unit; return rem<0 ? rem+unit:rem; }
struct Civil { Int year,month,day; };
__device__ Civil civil(Int days) {
    Int era=divideDown(days+719468,146097),offset=days+719468-era*146097;
    Int year=(offset-offset/1460+offset/36524-offset/146096)/365;
    Int ordinal=offset-(365*year+year/4-year/100),index=(5*ordinal+2)/153;
    return {year+400*era+(index>=10),index<10 ? index+3:index-9,ordinal-(153*index+2)/5+1};
}
__device__ Int daysFrom(Int year,Int month,Int day) {
    year-=month<=2; Int era=divideDown(year,400),offset=year-400*era;
    return era*146097+365*offset+offset/4-offset/100+(153*(month>2 ? month-3:month+9)+2)/5+day-719469;
}
__device__ Int lengthOfMonth(Int year,Int month) {
    return daysFrom(year+(month==12),month==12 ? 1:month+1,1)-daysFrom(year,month,1);
}
template<class Dest> __device__ Cell<Dest> makeDate(Int year,Int month,Int day) {
    if(year < -6000000 || year>6000000 || month<1 || month>12 || day<1 || day>lengthOfMonth(year,month)) return missing<Dest>(true);
    Int days=daysFrom(year,month,day);
    return magnitude(days)>=Word(dateMax) ? missing<Dest>(true):good(Dest(days));
}
template<class Dest,class Src> __device__ Cell<Dest> temporal(int op,Src input,Int months=0) {
    constexpr bool date=sizeof(Src)==4; constexpr Int limit=date ? dateMax:timeMax;
    Int raw=input,days=date ? raw:divideDown(raw,dayUnit),clock=date ? 0:positiveMod(raw,dayUnit);
    if(magnitude(raw)>=Word(limit)) {
        if(op==18 || op==20 || (op>=46 && op<=54)) return missing<Dest>();
        Int bound=sizeof(Dest)==4 ? dateMax:timeMax;
        return good(Dest(raw>0 ? bound:-bound-(raw < -limit && !(op==83 && date && sizeof(Dest)==8))));
    }
    if(op==54) return good(Dest(date ? double(raw)*86400.0:double(raw)/1e6));
    if(op==19 || op==39 || op==40) {
        Int unit=op==19 ? 60000000LL:op==39 ? 1000000LL:3600000000LL;
        return good(Dest(Int(date ? Word(days)*dayUnit:Word(divideDown(raw,unit))*unit)));
    }
    if(op==41 || op==55) return good(Dest(days));
    Civil parts=civil(days); Int monday=days-positiveMod(days+3,7),thursday=monday+3;
    if(op==83) {
        if(magnitude(months)>150000000ULL) return missing<Dest>(true);
        Int index=months+parts.month-1,year=parts.year+divideDown(index,12),month=positiveMod(index,12)+1;
        Int last=lengthOfMonth(year,month),next=daysFrom(year,month,parts.day>last ? last:parts.day);
        if(magnitude(next)>=Word(dateMax)) return missing<Dest>(true);
        if(date && sizeof(Dest)==4) return good(Dest(next));
        if(next < -timeMax/dayUnit || next>(timeMax-1-clock)/dayUnit) return missing<Dest>(true);
        return good(Dest(sizeof(Dest)==4 ? next:next*dayUnit+clock));
    }
    if(op>=42 && op<=45) {
        Int month=op==43 ? parts.month:op==44 ? (parts.month-1)/3*3+1:1;
        Int start=op==42 ? monday:daysFrom(parts.year,month,1);
        return good(Dest(sizeof(Dest)==4 ? start:Int(Word(start)*dayUnit)));
    }
    Int result=op==18 ? parts.year:op==20 ? clock/60000000%60:op==46 ? clock/1000000%60:
        op==47 ? clock/3600000000LL:op==48 ? parts.day:op==49 ? parts.month:op==50 ? (parts.month-1)/3+1:
        op==51 ? positiveMod(days+4,7):op==52 ? days-daysFrom(parts.year,1,1)+1:(thursday-daysFrom(civil(thursday).year,1,1))/7+1;
    return good(Dest(result));
}
)rtc";

constexpr char kernel[] = R"rtc((Inputs inputs, const uint64_t *d_const_slots, uint64_t rows,
    void* output, uint64_t* validity, int* error, const uint32_t* d_abort_flag, const unsigned char* preds) {
    __shared__ uint32_t s_wmask[2][8];
    __shared__ int s_abort[2];
    bool any_fail=false;
    bool any_null=false;
    const Word stride=Word(blockDim.x)*gridDim.x;
    uint32_t iter=0u;
    for(Word base=Word(blockIdx.x)*blockDim.x; base<rows; base+=stride, ++iter) {
        if((iter & 15u)==0u) {
            const uint32_t ab_slot=(iter>>4u) & 1u;
            if(threadIdx.x==0u) {
                s_abort[ab_slot]=(d_abort_flag && *static_cast<const volatile uint32_t*>(d_abort_flag)) ? 1:0;
            }
            __syncthreads();
            if(s_abort[ab_slot]) return;
        }
        const Word row=base+threadIdx.x;
        int lane_valid=0;
        if(row<rows) {
)rtc";

constexpr char finish[] = R"rtc(
        if(result.failed) any_fail=true;
        if(result.valid && !result.failed) lane_valid=1;
        else any_null=true;
        }
        if(validity) {
#if defined(__HIP_DEVICE_COMPILE__) || defined(__HIP_PLATFORM_AMD__)
            if(warpSize==64) {
                const Word w64=Word(__ballot(lane_valid));
                if((threadIdx.x & 63u)==0u) {
                    const Word word_idx=(base>>6)+Word(threadIdx.x>>6);
                    if((word_idx<<6)<rows) validity[word_idx]=w64;
                }
            } else {
                const uint32_t wbuf=iter & 1u;
                const uint32_t m=uint32_t(__ballot(lane_valid));
                if((threadIdx.x & 31u)==0u) s_wmask[wbuf][threadIdx.x>>5]=m;
                __syncthreads();
                if(threadIdx.x<4u) {
                    const Word word_idx=(base>>6)+threadIdx.x;
                    if((word_idx<<6)<rows) {
                        validity[word_idx]=Word(s_wmask[wbuf][threadIdx.x*2u]) | (Word(s_wmask[wbuf][threadIdx.x*2u+1u])<<32);
                    }
                }
            }
#else
            const uint32_t wbuf=iter & 1u;
            const uint32_t m=__ballot_sync(0xFFFFFFFFu, lane_valid);
            if((threadIdx.x & 31u)==0u) s_wmask[wbuf][threadIdx.x>>5]=m;
            __syncthreads();
            if(threadIdx.x<4u) {
                const Word word_idx=(base>>6)+threadIdx.x;
                if((word_idx<<6)<rows) {
                    validity[word_idx]=Word(s_wmask[wbuf][threadIdx.x*2u]) | (Word(s_wmask[wbuf][threadIdx.x*2u+1u])<<32);
                }
            }
#endif
        }
    }
    if(any_fail) atomicExch(error,1);
    if(any_null) atomicExch(&error[1],1);
}
}
)rtc";

constexpr const char *types[] = {"signed char", "short", "int", "Int", "Byte", "unsigned short",
                                 "unsigned", "Word", "float", "double", "Byte", nullptr, "Wide"};

bool Scalar(int dtype) {
    return dtype >= 0 && dtype <= TENZZA_DTYPE_I128 && types[dtype];
}

struct Register {
    int dtype = -1;
    string name;
};

struct Generator {
    Register regs[64];
    bool integer_ops = false, cast_ops = false, round_ops = false, decimal_ops = false, date_ops = false;
    string body;

    bool Instruction(const StructuralJitProgram &program, unsigned index);
};

bool Generator::Instruction(const StructuralJitProgram &program, unsigned index) {
    const auto &ins = program.instructions[index];
    const auto op = ins.opcode, dtype = ins.result_type;
    if (!Scalar(dtype) || ins.dst_reg >= 64) return false;
    const string type = types[dtype], code = to_string(op);
    const bool floating = expr::IsFloatDType(dtype);
    const bool wide = dtype == TENZZA_DTYPE_I128;
    const unsigned use = expr::RegisterOperands(op, ins.src1_reg, ins.aux_u8);
    const unsigned operands[] = {ins.src0_reg, ins.src1_reg, ins.src2_reg};
    string names[3], values[3], valid, failed;
    int source_types[3] = {-1,-1,-1};
    for (unsigned pos = 0; pos < 3; ++pos) {
        if (!(use & (1u << pos))) continue;
        if (operands[pos] >= 64 || regs[operands[pos]].name.empty()) return false;
        const auto &reg = regs[operands[pos]];
        source_types[pos] = reg.dtype;
        names[pos] = reg.name;
        values[pos] = reg.name + ".value";
        if (pos) { valid += " && "; failed += " || "; }
        valid += reg.name + ".valid";
        failed += reg.name + ".failed";
    }
    const auto &left = values[0], &right = values[1];
    const auto &first = names[0], &second = names[1];
    const string cmp = "compare(" + left + "," + right + ")";
    const string slot = "d_const_slots[" + to_string(ins.const_slot_idx) + "]";
    const string null = "missing<" + type + ">()", failure = "missing<" + type + ">(true)";
    const auto good = [&](const string &value) { return "good(static_cast<" + type + ">(" + value + "))"; };
    const auto optional = [&](int cap) {
        if (use == 1) return "Int(" + slot + ")";
        if (cap && expr::IsUnsignedIntDType(source_types[1]))
            return "Int(" + right + ">" + to_string(cap) + " ? " + to_string(cap) + ":" + right + ")";
        return "Int(" + right + ")";
    };
    string result;
    bool strict = use != 0;
    switch (op) {
    case TENZZA_EOP_COLUMN: {
        if (ins.src0_reg >= program.num_inputs) return false;
        const auto &input = program.inputs[ins.src0_reg];
        if (input.storage_kind != TENZZA_STORAGE_FLAT || input.dtype != dtype) return false;
        const string column = to_string(ins.src0_reg);
        result = "load<" + type + ">(inputs.data[" + column + "]," +
                 (input.has_nulls ? "inputs.valid[" + column + "]" : "nullptr") + ",row)";
        if (dtype == TENZZA_DTYPE_BOOL) result = "boolean(" + result + ")";
        break;
    }
    case TENZZA_EOP_CONSTANT:
        if (ins.const_slot_idx >= kSlots) return false;
        if (ins.flags & 1) result = null;
        else if (wide) result = "good(Wide(Bits(d_const_slots[64+" + to_string(ins.const_slot_idx) + "])<<64 | " + slot + "))";
        else if (floating) result = good((dtype == TENZZA_DTYPE_F32 ? "asFloat(" : "asDouble(") + slot + ")");
        else result = good(slot + (dtype == TENZZA_DTYPE_BOOL ? "!=0" : ""));
        break;
    case TENZZA_EOP_STRING_PRED_REF:
        result = "predicate(preds ? preds[" + to_string(ins.src0_reg) + "*rows+row]:2)";
        break;
    case TENZZA_EOP_REFERENCE:
        result = first;
        break;
    case TENZZA_EOP_CASE_WHEN:
    case TENZZA_EOP_COALESCE:
        strict = false;
        failed = first + ".failed";
        result = first + ".valid" + (op == TENZZA_EOP_CASE_WHEN ? " && " + left + " ? " + second + ":" + names[2]
                                                               : " ? " + first + ":" + second);
        break;
    case TENZZA_EOP_AND:
    case TENZZA_EOP_OR: {
        strict = false;
        const bool either = op == TENZZA_EOP_OR;
        const string test = either ? "" : "!";
        result = "(" + first + ".valid && " + test + left + ") || (" + second + ".valid && " + test + right +
                 ") ? " + good(either ? "1" : "0") + " : (" + valid + " ? " + good(either ? "0" : "1") + ":" + null + ")";
        break;
    }
    case TENZZA_EOP_NOT: result = good("!" + left); break;
    case TENZZA_EOP_IS_NULL:
    case TENZZA_EOP_IS_NOT_NULL:
        strict = false;
        result = good((op == TENZZA_EOP_IS_NULL ? "!" : "") + first + ".valid");
        break;
    case TENZZA_EOP_IS_TRUE:
    case TENZZA_EOP_IS_FALSE:
    case TENZZA_EOP_IS_NOT_TRUE:
    case TENZZA_EOP_IS_NOT_FALSE:
        strict = false;
        result = good(string(op >= TENZZA_EOP_IS_NOT_TRUE ? "!(" : "(") + first + ".valid && " +
                      (op == TENZZA_EOP_IS_FALSE || op == TENZZA_EOP_IS_NOT_FALSE ? "!" : "") + left + ")");
        break;
    case TENZZA_EOP_IS_DISTINCT_FROM:
    case TENZZA_EOP_IS_NOT_DISTINCT_FROM:
        strict = false;
        result = good(string(op == TENZZA_EOP_IS_DISTINCT_FROM ? "!(" : "(") + first + ".valid==" + second +
                      ".valid && (!" + first + ".valid || " + cmp + "==0))");
        break;
    case TENZZA_EOP_NULLIF:
        strict = false;
        result = valid + " && " + cmp + "==0 ? " + null + ":" + first;
        break;
    case TENZZA_EOP_GREATEST:
    case TENZZA_EOP_LEAST:
        strict = false;
        result = "!" + first + ".valid || (" + second + ".valid && " + cmp +
                 (op == TENZZA_EOP_GREATEST ? "<0" : ">0") + ") ? " + second + ":" + first;
        break;
    case TENZZA_EOP_EQUAL:
    case TENZZA_EOP_NOT_EQUAL:
    case TENZZA_EOP_LESS_THAN:
    case TENZZA_EOP_LESS_THAN_OR_EQUAL:
    case TENZZA_EOP_GREATER_THAN:
    case TENZZA_EOP_GREATER_THAN_OR_EQUAL: {
        constexpr const char *tests[] = {"==0", "!=0", "<0", "<=0", ">0", ">=0"};
        result = good(cmp + tests[op - TENZZA_EOP_EQUAL]);
        break;
    }
    case TENZZA_EOP_ADD:
    case TENZZA_EOP_SUBTRACT:
    case TENZZA_EOP_MULTIPLY:
    case TENZZA_EOP_DIVIDE:
    case TENZZA_EOP_MOD:
    case TENZZA_EOP_INT_DIV:
        if (floating) {
            if (op == TENZZA_EOP_DIVIDE)
                result = good("canonical(" + type + "(double(" + left + "))/" + type + "(double(" + right + ")))" );
            else if (op == TENZZA_EOP_MOD || op == TENZZA_EOP_INT_DIV)
                result = right + "==0 ? " + null + ":" + good((dtype == TENZZA_DTYPE_F32 ? "fmodf(" : "fmod(") + left + "," + right + ")");
            else result = good(left + (op == TENZZA_EOP_ADD ? "+" : op == TENZZA_EOP_SUBTRACT ? "-" : "*") + right);
        } else if (wide) {
            if (op > TENZZA_EOP_MULTIPLY) return false;
            decimal_ops = true;
            result = "fixed<Wide>(" + code + "," + left + "," + right + ",0,0)";
        } else {
            integer_ops = true;
            result = "arithmetic<" + type + ">(" + code + "," + left + "," + right + ")";
        }
        break;
    case TENZZA_EOP_DECIMAL_ADD:
    case TENZZA_EOP_DECIMAL_SUBTRACT:
    case TENZZA_EOP_DECIMAL_MULTIPLY:
    case TENZZA_EOP_DECIMAL128_ADD:
    case TENZZA_EOP_DECIMAL128_SUB:
    case TENZZA_EOP_DECIMAL128_MUL:
    case TENZZA_EOP_DECIMAL_DIV:
    case TENZZA_EOP_DECIMAL128_DIV: {
        decimal_ops = true;
        const bool division = op >= TENZZA_EOP_DECIMAL_DIV;
        const int action = division ? 6 : 3 + op - (op >= TENZZA_EOP_DECIMAL128_ADD ? TENZZA_EOP_DECIMAL128_ADD : TENZZA_EOP_DECIMAL_ADD);
        const int width = wide ? (ins.aux_u8 ? ins.aux_u8 : 38) :
            expr::ResolveDecimalWidth(ins.aux_u8, division ? 0 : ins.imm_i64, dtype == TENZZA_DTYPE_I32 ? 9 : 18);
        if (width > 38) return false;
        const auto shift = division ? ins.imm_i64 : 0;
        result = "fixed<" + type + ">(" + to_string(action) + "," + left + "," + right + "," + to_string(width) + "," +
                 to_string(shift < -38 ? -39 : shift > 38 ? 39 : shift) + ")";
        break;
    }
    case TENZZA_EOP_DECIMAL_ROUND:
    case TENZZA_EOP_DECIMAL_TRUNC: {
        if (use == 1 && ins.const_slot_idx >= kSlots) return false;
        decimal_ops = true;
        int width = ins.aux_u8 ? ins.aux_u8 : wide ? 38 : dtype == TENZZA_DTYPE_I16 ? 4 : dtype == TENZZA_DTYPE_I32 ? 9 : 18;
        if (width > (wide ? 38 : 18)) width = wide ? 38 : 18;
        result = "quantize<" + type + ">(" + left + "," + optional(64) + "," + to_string(width) + "," +
                 to_string(uint32_t(ins.imm_u64)) + "u," + to_string(ins.imm_u64 >> 32) + "u," +
                 (op == TENZZA_EOP_DECIMAL_ROUND ? "true" : "false") + ")";
        break;
    }
    case TENZZA_EOP_CAST:
    case TENZZA_EOP_TRY_CAST:
        if (ins.flags & expr::cast::kLogicalCast || (op == TENZZA_EOP_TRY_CAST && ins.aux_u8)) return false;
        if (dtype == TENZZA_DTYPE_BOOL) result = good(left + "!=0");
        else if (wide) {
            if (expr::IsFloatDType(source_types[0])) return false;
            result = good(left);
        } else if (source_types[0] == TENZZA_DTYPE_I128) {
            if (floating) return false;
            result = left + "<lower<" + type + ">() || " + left + ">Wide(upper<" + type + ">()) ? " +
                     (op == TENZZA_EOP_CAST ? failure : null) + ":" + good(left);
        } else {
            cast_ops = true;
            result = "convert<" + type + ">(" + left + (op == TENZZA_EOP_CAST ? ",true)" : ",false)");
        }
        break;
    case TENZZA_EOP_NEG:
    case TENZZA_EOP_ABS:
        if (floating) result = good(op == TENZZA_EOP_NEG ? "-" + left :
                                   (dtype == TENZZA_DTYPE_F32 ? "fabsf(" : "fabs(") + left + ")");
        else if (expr::IsUnsignedIntDType(dtype)) {
            if (op == TENZZA_EOP_NEG) return false;
            result = first;
        } else {
            const string minimum = wide ? "Wide(Bits(1)<<127)" : "lower<" + type + ">()";
            result = left + "==" + minimum + " ? " + failure + ":" +
                     good(op == TENZZA_EOP_NEG ? "-" + left : left + "<0 ? -" + left + ":" + left);
        }
        break;
    case TENZZA_EOP_FLOOR:
    case TENZZA_EOP_CEIL:
    case TENZZA_EOP_TRUNC:
    case TENZZA_EOP_SQRT:
    case TENZZA_EOP_POW:
    case TENZZA_EOP_LN:
    case TENZZA_EOP_LOG10:
    case TENZZA_EOP_EXP: {
        constexpr const char *functions[] = {"floor", "ceil", "trunc", "", "", "sqrt", "pow", "log", "log10", "exp"};
        string function = functions[op - TENZZA_EOP_FLOOR];
        if (dtype == TENZZA_DTYPE_F32) function += "f";
        result = floating ? good(function + "(" + left + (op == TENZZA_EOP_POW ? "," + right : "") + ")") : first;
        if (op == TENZZA_EOP_SQRT) result = left + "<0 ? " + failure + ":" + result;
        if (op == TENZZA_EOP_LN || op == TENZZA_EOP_LOG10) result = left + "<=0 ? " + failure + ":" + result;
        break;
    }
    case TENZZA_EOP_SIGN:
        result = good("(" + left + ">0)-(" + left + "<0)");
        break;
    case TENZZA_EOP_ROUND:
        if (use == 1 && ins.const_slot_idx >= kSlots) return false;
        round_ops = true;
        result = good("roundedValue(" + left + "," + optional(400) + ")");
        break;
    case TENZZA_EOP_BIT_AND: result = good(left + " & " + right); break;
    case TENZZA_EOP_BIT_OR: result = good(left + " | " + right); break;
    case TENZZA_EOP_BIT_XOR: result = good(left + " ^ " + right); break;
    case TENZZA_EOP_BIT_NOT: result = good("~" + left); break;
    case TENZZA_EOP_BIT_SHL:
    case TENZZA_EOP_BIT_SHR: {
        const string past = "Word(" + right + ")>=8*sizeof(" + type + ")";
        if (op == TENZZA_EOP_BIT_SHR) result = good(past + " ? 0:" + left + ">>" + right);
        else result = left + "<0 || " + right + "<0 ? " + failure + " : !" + left + " ? " + first + " : " + past +
                      " || Word(" + left + ")>(upper<" + type + ">()>>" + right + ") ? " + failure + ":" +
                      good("Word(" + left + ")<<" + right);
        break;
    }
    case TENZZA_EOP_EPOCH_MS:
        result = (expr::IsUnsignedIntDType(source_types[0]) ? "Word(" : "magnitude(") + left +
                 ")>9223372036854775ULL ? " + failure + ":" + good("Int(" + left + ")*1000");
        break;
    case TENZZA_EOP_MAKE_DATE:
        date_ops = true;
        result = "makeDate<" + type + ">(" + left + "," + right + "," + values[2] + ")";
        if (source_types[0] == TENZZA_DTYPE_U64) result = left + ">6000000 ? " + failure + ":" + result;
        break;
    case TENZZA_EOP_ADD_MONTHS_INTERVAL:
        if (use == 1 && ins.const_slot_idx >= kSlots) return false;
        date_ops = true;
        result = "temporal<" + type + ">(" + code + "," + left + "," + optional(0) + ")";
        if (source_types[1] == TENZZA_DTYPE_U64) result = right + ">9223372036854775807ULL ? " + failure + ":" + result;
        break;
    default:
        if (!(op >= TENZZA_EOP_EXTRACT_YEAR && op <= TENZZA_EOP_EXTRACT_MINUTE) &&
            !(op >= TENZZA_EOP_DATE_TRUNC_SECOND && op <= TENZZA_EOP_TIMESTAMP_TO_DATE)) return false;
        date_ops = true;
        result = "temporal<" + type + ">(" + code + "," + left + ")";
        break;
    }
    if (strict) result = valid + " ? (" + result + "):" + null;
    if (!failed.empty()) result = "depend((" + result + ")," + failed + ")";
    const string name = "reg" + to_string(index);
    body += "        const auto " + name + "=" + result + ";\n";
    regs[ins.dst_reg] = {dtype, name};
    return true;
}

}

bool CudaHipEmitter::Eligible(const StructuralJitProgram &program) const {
    if (!program.num_instructions || program.num_instructions > kSlots || program.num_inputs > kMaxInputs ||
        program.output_reg >= 64) return false;
    int registers[64];
    for (auto &dtype : registers) dtype = -1;
    for (unsigned index = 0; index < program.num_instructions; ++index) {
        const auto &ins = program.instructions[index];
        const auto op = ins.opcode, dtype = ins.result_type;
        if (!Scalar(dtype) || ins.dst_reg >= 64 || !op || op > TENZZA_EOP_DECIMAL128_DIV ||
            op == TENZZA_EOP_STRING_SLICE_LIT || op == TENZZA_EOP_STRING_SUBSTR) return false;
        const unsigned use = expr::RegisterOperands(op, ins.src1_reg, ins.aux_u8);
        const unsigned operands[] = {ins.src0_reg, ins.src1_reg, ins.src2_reg};
        for (unsigned pos = 0; pos < 3; ++pos)
            if ((use & (1u << pos)) && (operands[pos] >= 64 || registers[operands[pos]] < 0)) return false;
        if (op == TENZZA_EOP_COLUMN && (ins.src0_reg >= program.num_inputs ||
            program.inputs[ins.src0_reg].storage_kind != TENZZA_STORAGE_FLAT ||
            program.inputs[ins.src0_reg].dtype != dtype)) return false;
        if ((op == TENZZA_EOP_CONSTANT || (use == 1 && (op == TENZZA_EOP_ROUND || op == TENZZA_EOP_ADD_MONTHS_INTERVAL ||
             op == TENZZA_EOP_DECIMAL_ROUND || op == TENZZA_EOP_DECIMAL_TRUNC))) && ins.const_slot_idx >= kSlots) return false;
        if (op == TENZZA_EOP_CAST || op == TENZZA_EOP_TRY_CAST) {
            const auto src = registers[ins.src0_reg];
            if ((ins.flags & expr::cast::kLogicalCast) || (op == TENZZA_EOP_TRY_CAST && ins.aux_u8) ||
                (dtype == TENZZA_DTYPE_I128 && expr::IsFloatDType(src)) ||
                (src == TENZZA_DTYPE_I128 && expr::IsFloatDType(dtype))) return false;
        }
        if (op == TENZZA_EOP_NEG && expr::IsUnsignedIntDType(dtype)) return false;
        if (op == TENZZA_EOP_DIVIDE && !expr::IsFloatDType(dtype) &&
            (registers[ins.src0_reg] != dtype || registers[ins.src1_reg] != dtype)) return false;
        if ((op == TENZZA_EOP_ROUND || (op >= TENZZA_EOP_BIT_AND && op <= TENZZA_EOP_BIT_NOT)) &&
            (dtype == TENZZA_DTYPE_I128 ||
             ((use & 1u) && registers[ins.src0_reg] == TENZZA_DTYPE_I128) ||
             ((use & 2u) && registers[ins.src1_reg] == TENZZA_DTYPE_I128))) return false;
        registers[ins.dst_reg] = dtype;
    }
    return registers[program.output_reg] == program.output_dtype;
}

bool CudaHipEmitter::Emit(const StructuralJitProgram &program, string &source, string &entry, string &error) const {
    source.clear();
    entry.clear();
    error.clear();
    if (!Eligible(program)) {
        error = "Unsupported JIT program shape";
        return false;
    }
    Generator generator;
    for (unsigned index = 0; index < program.num_instructions; ++index) {
        if (!generator.Instruction(program, index)) {
            error = "Unsupported JIT instruction at " + to_string(index);
            return false;
        }
    }
    char suffix[33];
    std::snprintf(suffix, sizeof(suffix), "%016llx%016llx", static_cast<unsigned long long>(program.signature.hi),
                  static_cast<unsigned long long>(program.signature.lo));
    entry = string("tenzza_jit_k_") + suffix;
    source = core;
    if (generator.integer_ops) source += integers;
    if (generator.cast_ops) source += casts;
    if (generator.round_ops) source += rounding;
    if (generator.decimal_ops) source += decimal;
    if (generator.date_ops) source += calendar;
    source += "extern \"C\" __global__ void " + entry + kernel + generator.body;
    source += "        const auto result=" + generator.regs[program.output_reg].name + ";\n";
    const string type = types[program.output_dtype];
    if (program.output_dtype == TENZZA_DTYPE_I128) {
        source += "        storeWide(output,row,result.valid && !result.failed ? result.value : Wide(0));\n";
    } else {
        source += "        static_cast<" + type + "*>(output)[row]=result.valid && !result.failed ? result.value : static_cast<" + type + ">(0);\n";
    }
    source += finish;
    return true;
}

}
