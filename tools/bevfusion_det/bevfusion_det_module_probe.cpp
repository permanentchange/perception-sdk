#include <filesystem>
#include <iostream>
#include <string>
namespace perception::bevfusion_det {int ProbeModules(const std::string&,const std::filesystem::path&,const std::filesystem::path&,int);}
int main(int argc,char** argv){
    if(argc!=5){std::cerr<<"Usage: bevfusion_det_module_probe config.yaml reference-bin-dir NEW-output-dir device\n";return 2;}
    try{return perception::bevfusion_det::ProbeModules(argv[1],argv[2],argv[3],std::stoi(argv[4]));}
    catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}
