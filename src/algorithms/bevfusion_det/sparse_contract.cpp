#include "sparse_contract.hpp"
#include "ops.hpp"
#include <onnx/onnx-ml.pb.h>
#include <fstream>
#include <map>
#include <climits>
#include <set>
namespace perception::bevfusion_det {
namespace {
void Check(bool ok,const std::string& why){Require(ok,"Unsupported sparse graph: "+why,ErrorCode::ModelLoadFailed);}
using Attributes=std::map<std::string,const onnx::AttributeProto*>;
int Integer(const Attributes& a,const std::string& key){auto p=a.find(key);Check(p!=a.end()&&p->second->has_i(),"missing "+key);auto n=p->second->i();Check(n>=INT_MIN&&n<=INT_MAX,"integer overflow");return n;}
std::string String(const Attributes& a,const std::string& key){auto p=a.find(key);Check(p!=a.end()&&p->second->has_s(),"missing "+key);return p->second->s();}
std::vector<std::int64_t> Ints(const Attributes& a,const std::string& key){auto p=a.find(key);Check(p!=a.end(),"missing "+key);return {p->second->ints().begin(),p->second->ints().end()};}
std::array<int,3> Triple(const Attributes& a,const std::string& key){auto v=Ints(a,key);Check(v.size()==3,"invalid "+key);std::array<int,3> out{};for(int i=0;i<3;++i){Check(v[i]>=0&&v[i]<=INT_MAX,"invalid "+key);out[i]=v[i];}return out;}
struct Tensor {std::array<int,3> grid;int lineage,channels;bool dense=false,folded=false;};
}
SparseContract LoadSparseContract(const std::string& file,const ModelSpec& spec){
    std::ifstream f(file,std::ios::binary);onnx::ModelProto model;Check(bool(f)&&model.ParseFromIstream(&f),"cannot read ONNX");
    const auto& g=model.graph();Check(g.input_size()==1&&g.output_size()==1,"expected one input/output");
    SparseContract out;out.input_name=g.input(0).name();out.output_name=g.output(0).name();out.input_shape=spec.sparse_shape;
    std::map<std::string,Tensor> tensors{{out.input_name,{spec.sparse_shape,0,5}}};int lineage=0;
    std::map<std::string,std::string> rulebooks;
    for(const auto& n:g.node()){
        Check(n.output_size()==1&&n.input_size()>=1&&!tensors.count(n.output(0)),"invalid tensor topology");
        Check(tensors.count(n.input(0)),"unresolved input");auto value=tensors.at(n.input(0));
        Attributes a;for(const auto& attr:n.attribute())Check(a.emplace(attr.name(),&attr).second,"duplicate attribute");
        const auto op=n.op_type();
        if(op=="SparseConvolution"){
            Check(!value.dense&&n.input_size()==3,"invalid convolution inputs");SparseStage s;s.name=n.name();s.input=value.lineage;
            Check(Integer(a,"ndim")==3&&Integer(a,"groups")==1&&Integer(a,"inverse")==0&&Integer(a,"transposed")==0,"convolution mode");
            Check(Integer(a,"in_channels")==value.channels&&Integer(a,"out_channels")>0,"channel mismatch");
            Check(String(a,"precision")=="fp16"&&String(a,"output_precision")=="fp16","precision");
            s.input_shape=Triple(a,"input_spatial_shape");s.output_shape=Triple(a,"output_spatial_shape");
            s.kernel=Triple(a,"kernel_size");s.stride=Triple(a,"stride");s.padding=Triple(a,"padding");s.dilation=Triple(a,"dilation");
            Check(Triple(a,"output_padding")==std::array<int,3>{0,0,0},"output padding");
            const int subm=Integer(a,"subm");Check(subm==0||subm==1,"subm flag");s.subm=subm;s.bound=Integer(a,"output_bound");Check(s.bound>0,"output_bound");
            Check(s.input_shape==value.grid,"spatial input mismatch");std::int64_t cells=1,kernel_cells=1;
            for(int i=0;i<3;++i){Check(s.kernel[i]>0&&s.stride[i]>0&&s.dilation[i]>0&&s.output_shape[i]>0,"conv dimensions");
                Check(cells<=INT_MAX/s.output_shape[i]&&kernel_cells<=INT_MAX/s.kernel[i],"conv dimension overflow");cells*=s.output_shape[i];kernel_cells*=s.kernel[i];
                const auto extent=std::int64_t(s.input_shape[i])+2LL*s.padding[i]-std::int64_t(s.dilation[i])*(s.kernel[i]-1)-1;
                Check(extent>=0,"negative conv extent");
                if(s.subm)Check(s.stride[i]==1&&s.output_shape[i]==s.input_shape[i],"subm grid/stride");
                else Check(extent/s.stride[i]+1==s.output_shape[i],"output spatial shape");}
            Check(std::int64_t(s.bound)*Integer(a,"out_channels")<=INT_MAX&&std::int64_t(s.bound)*kernel_cells<=INT_MAX,"sparse capacity/index overflow");
            auto book=a.find("rulebook");
            if(book!=a.end()&&!book->second->s().empty()){
                std::string signature=std::to_string(s.input)+":"+std::to_string(s.subm);
                for(const auto* values:{&s.input_shape,&s.output_shape,&s.kernel,&s.stride,&s.padding,&s.dilation})for(auto v:*values)signature+=":"+std::to_string(v);
                const auto inserted=rulebooks.emplace(book->second->s(),signature);
                Check(inserted.second||inserted.first->second==signature,"inconsistent rulebook reuse");
            }
            s.output=s.subm?s.input:++lineage;out.stages.push_back(s);value={s.output_shape,s.output,Integer(a,"out_channels")};
        }else if(op=="Add"){
            Check(n.input_size()==2&&tensors.count(n.input(1))&&!value.dense,"invalid residual");auto b=tensors.at(n.input(1));
            Check(!b.dense&&b.lineage==value.lineage&&b.grid==value.grid&&b.channels==value.channels,"residual coordinate lineage");
        }else if(op=="Relu")Check(n.input_size()==1&&!value.dense,"invalid relu");
        else if(op=="ScatterDense"){
            Check(n.input_size()==1&&!value.dense&&Triple(a,"input_spatial_shape")==value.grid&&String(a,"format")=="zyx"&&String(a,"output_layout")=="NCHW","dense layout");
            auto shape=Ints(a,"output_shape");Check(shape==std::vector<std::int64_t>(spec.sparse_dense.begin(),spec.sparse_dense.end()),"dense shape/spec mismatch");
            Check(shape[1]==value.channels&&shape[2]==value.grid[0]&&shape[3]==value.grid[1]&&shape[4]==value.grid[2],"dense shape/topology mismatch");value.dense=true;
        }else if(op=="Reshape"){
            Check(n.input_size()==1&&value.dense&&!value.folded,"invalid fold");Check(Ints(a,"dims")==std::vector<std::int64_t>{1,spec.lidar_channels,spec.bev[0],spec.bev[1]},"fold/spec mismatch");value.folded=true;
        }else Check(false,"operator "+op);
        tensors.emplace(n.output(0),value);
    }
    Check(!out.stages.empty()&&tensors.count(out.output_name)&&tensors.at(out.output_name).folded,"missing native YX output fold");return out;
}
}
