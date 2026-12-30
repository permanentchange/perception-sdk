#pragma once
// [EXAMPLE ONLY] PCD reader, NOT included in the installed SDK.
// Output is always interleaved Float32 XYZIH.
// Optional extra scalar fields may be skipped by file adapters; SDK semantics stay outside this reader.
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <istream>
#include <limits>
#include <locale>
#include <map>
#include <sstream>
#include <set>
#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

namespace perception::example {
inline std::uint64_t unsigned_number(const std::string& text) {
    if(text.empty() || text.find_first_not_of("0123456789")!=std::string::npos)
        throw std::runtime_error("expected unsigned decimal: "+text);
    std::size_t used=0;
    const auto n=std::stoull(text,&used);
    if(used!=text.size()) throw std::runtime_error("invalid unsigned integer");
    return n;
}
inline std::vector<float> ReadPcd(std::istream& input,bool allow_extra_fields=false) {
    static_assert(sizeof(float)==4 && std::numeric_limits<float>::is_iec559);
    constexpr std::uint64_t point_limit=2000000; // tool allocation guard; model has its own cap
    std::map<std::string,std::vector<std::string>> header;
    std::string line;
    for(int i=0;i<64 && std::getline(input,line);++i) {
        if(line.size()>4096) throw std::runtime_error("PCD header line too long");
        std::istringstream tokens(line); tokens.imbue(std::locale::classic());
        std::string key,value;
        if(!(tokens>>key) || key.front()=='#') continue;
        std::vector<std::string> values;
        while(tokens>>value) values.push_back(value);
        if(!header.emplace(key,std::move(values)).second)
            throw std::runtime_error("duplicate PCD header: "+key);
        if(key=="DATA") break;
    }
    auto get=[&](const std::string& key)->const std::vector<std::string>& {
        const auto it=header.find(key);
        if(it==header.end()) throw std::runtime_error("missing PCD header: "+key);
        return it->second;
    };
    auto one=[&](const std::string& key)->std::string {
        const auto& v=get(key);
        if(v.size()!=1) throw std::runtime_error("invalid PCD header: "+key);
        return v.front();
    };
    const auto format=one("DATA");
    if(format!="ascii" && format!="binary") throw std::runtime_error("PCD supports ascii/binary only");
    const auto n=unsigned_number(one("POINTS"));
    const auto w=unsigned_number(one("WIDTH")), h=unsigned_number(one("HEIGHT"));
    if(n>point_limit || h==0 || h>point_limit || w>point_limit || w*h!=n)
        throw std::runtime_error("PCD dimensions/count exceed tool limits or disagree");
    const auto& fields=get("FIELDS"); const auto& sizes=get("SIZE"); const auto& types=get("TYPE");
    const auto count=header.count("COUNT")?get("COUNT"):std::vector<std::string>(fields.size(),"1");
    if(fields.size()<3 || fields.size()>(allow_extra_fields?32u:5u) || sizes.size()!=fields.size() ||
       types.size()!=fields.size() || count.size()!=fields.size())
        throw std::runtime_error("unsupported PCD field layout");
    const std::array<std::string,5> names{"x","y","z","intensity","has_intensity"};
    std::array<bool,5> present{};
    struct Field {std::size_t target,offset,size;};
    std::vector<Field> layout;
    std::size_t stride=0;std::set<std::string> seen;
    for(std::size_t i=0;i<fields.size();++i) {
        const auto it=std::find(names.begin(),names.end(),fields[i]);
        if(!seen.insert(fields[i]).second)throw std::runtime_error("duplicate PCD field");
        if(it==names.end()) {
            const bool supported=(types[i]=="F"&&(sizes[i]=="4"||sizes[i]=="8")) ||
                ((types[i]=="U"||types[i]=="I")&&(sizes[i]=="1"||sizes[i]=="2"||sizes[i]=="4"));
            if(!allow_extra_fields||!supported||count[i]!="1")throw std::runtime_error("unsupported PCD field: "+fields[i]);
            const auto size=static_cast<std::size_t>(unsigned_number(sizes[i]));
            layout.push_back({names.size(),stride,size});stride+=size;continue;
        }
        const auto k=static_cast<std::size_t>(it-names.begin());
        if(present[k] || count[i]!="1") throw std::runtime_error("duplicate/non-scalar PCD field");
        const bool f32=types[i]=="F" && sizes[i]=="4";
        const bool u8=types[i]=="U" && sizes[i]=="1";
        if(!f32 && !(k>=3 && u8)) throw std::runtime_error("unsupported PCD scalar: "+fields[i]);
        present[k]=true;
        const std::size_t size=f32?4:1;
        layout.push_back({k,stride,size}); stride+=size;
    }
    if(!present[0] || !present[1] || !present[2] || (present[4] && !present[3]))
        throw std::runtime_error("PCD requires XYZ; has_intensity requires intensity");
    std::vector<float> points(static_cast<std::size_t>(n)*5);
    std::array<unsigned char,256> record{};
    if(stride>record.size())throw std::runtime_error("PCD point stride exceeds tool limit");
    for(std::size_t i=0;i<static_cast<std::size_t>(n);++i) {
        auto* dst=points.data()+i*5;
        dst[4]=present[3]?1.0f:0.0f;
        if(format=="binary" && !input.read(reinterpret_cast<char*>(record.data()),static_cast<std::streamsize>(stride)))
            throw std::runtime_error("truncated binary PCD");
        for(const auto& field:layout) {
            float value=0;
            if(format=="ascii") {
                std::string token;
                if(!(input>>token)) throw std::runtime_error("truncated ascii PCD");
                if(field.target==names.size()) {
                    char* end=nullptr;(void)std::strtod(token.c_str(),&end);
                    if(end==token.c_str()||*end!='\0')throw std::runtime_error("invalid extra PCD scalar");
                    continue;
                }
                if(field.size==1) {
                    const auto v=unsigned_number(token);
                    if(v>255) throw std::runtime_error("PCD UInt8 out of range");
                    value=static_cast<float>(v);
                } else {
                    char* end=nullptr;
                    value=std::strtof(token.c_str(),&end);
                    if(end==token.c_str() || *end!='\0') throw std::runtime_error("invalid PCD float");
                }
            } else if(field.target==names.size())continue;
            else if(field.size==1) value=static_cast<float>(record[field.offset]);
            else {
                std::uint32_t bits=0;
                for(unsigned k=0;k<4;++k) bits|=std::uint32_t(record[field.offset+k])<<(8*k);
                std::memcpy(&value,&bits,4);
            }
            dst[field.target]=value;
        }
    }
    if(format=="ascii") {std::string extra; if(input>>extra) throw std::runtime_error("extra ascii PCD data");}
    else if(input.peek()!=std::char_traits<char>::eof()) throw std::runtime_error("extra binary PCD data");
    if(input.bad()) throw std::runtime_error("PCD input I/O failure");
    return points;
}
} // namespace perception::example
