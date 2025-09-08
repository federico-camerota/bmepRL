


g++ -c -Ofast -fopenmp -fPIC bridge.cc features_f.cc subtrees_f.cc subtrees_spr.cc bme_f.cc fastme.cc SPR.cc  bNNI.cc graph.cc heap.cc traverse.cc initialiser.cc utils.cc
g++ -shared -Wl,-soname,bridge.so -o bridge.so bridge.o features_f.o subtrees_f.o subtrees_spr.o bme_f.o  bNNI.o graph.o heap.o SPR.o traverse.o utils.o initialiser.o fastme.o -fopenmp -lm -lpthread



# g++ -c -fopenmp -fPIC bridge.cc 
# g++ -shared -Wl,-soname,bridge.so -o bridge.so. bridge.o 

rm *.o

