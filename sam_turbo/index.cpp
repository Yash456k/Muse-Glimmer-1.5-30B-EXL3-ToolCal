// Build only. Input is the stock loader's checked int32 token section, with -1 boundaries.
// One little-endian flat table. The runner needs no custom compiled code.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <utility>
#include <vector>

using U = uint32_t;
using Key = uint64_t;
using Item = std::pair<Key,U>;
constexpr Key seed=14695981039346656037ULL, multiplier=1099511628211ULL;

int main() {
    std::vector<int32_t> ids;
    int32_t buf[4096];
    while (auto n=fread(buf,4,4096,stdin)) ids.insert(ids.end(),buf,buf+n);
    if (ids.empty() || ids.back()!=-1 || ferror(stdin)) return 1;
    std::vector<Item> pairs, entries;
    std::vector<U> words;
    pairs.reserve(ids.size());
    for (size_t order=1;order<=5;++order) {
        pairs.clear();
        for (size_t i=order;i<ids.size();++i) {
            if (ids[i]<0) continue;
            Key key=seed;
            bool valid=true;
            for (size_t j=1;j<=order;++j) {
                if (ids[i-j]<0) {valid=false;break;}
                key=(key^(ids[i-j]+1))*multiplier;
            }
            if (valid) pairs.emplace_back(key,ids[i]);
        }
        std::sort(pairs.begin(),pairs.end());
        std::vector<std::pair<U,U>> freq;
        for (size_t first=0;first<pairs.size();) {
            size_t i=first;
            auto key=pairs[i].first;
            freq.clear();
            do {
                size_t start=i++;
                while (i<pairs.size() && pairs[i]==pairs[start]) ++i;
                freq.emplace_back(U(i-start),pairs[start].second);
            } while (i<pairs.size() && pairs[i].first==key);
            U total=U(i-first);
            first=i;
            if (total < (order==1 ? 1u : order<4 ? 3u : 4u)) continue;
            U n=std::min<U>(7,freq.size());
            std::partial_sort(freq.begin(),freq.begin()+n,freq.end(),std::greater<>());
            entries.emplace_back(key,U(words.size()));
            words.insert(words.end(),{U(key),U(key>>32),total*8+n});
            for (U j=0;j<n;++j) {
                words.push_back(freq[j].second);
                words.push_back(freq[j].first);
            }
        }
    }
    U slots=U(entries.size()*3/2)+17;
    std::vector<U> table(slots+4);
    table[0]=0x314d4153; table[1]=slots; table[2]=U(entries.size()); table[3]=U(words.size());
    for (auto [key,off]:entries) {
        U slot=U(key%slots);
        while (table[4+slot]) {
            auto pos=table[4+slot]-slots-4;
            if (words[pos]==U(key) && words[pos+1]==U(key>>32))
                throw std::runtime_error("duplicate context key");
            slot=(slot+1)%slots;
        }
        table[4+slot]=off+slots+4;
    }
    if (fwrite(table.data(),4,table.size(),stdout)!=table.size() ||
        fwrite(words.data(),4,words.size(),stdout)!=words.size() || fflush(stdout)) return 2;
}
