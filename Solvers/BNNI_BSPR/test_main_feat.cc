#include "fastme.h"
#include <stdio.h>
#include <stdlib.h>
#include <stdarg.h>
#include <math.h>
#include <time.h>
#include <string.h>
#include <fcntl.h>
#include <getopt.h>
#include <ctype.h>
#include <errno.h>
#include <float.h>
#include <libgen.h>
#include <assert.h>
#include <iostream>
#include <fstream>

#include <iostream>
#include <iomanip>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>
#include <tuple>
#include "features.h"
#include "fastme.h"
#include "features_f.h"
#include "results.h"


using string = std::string;

int** fill_int_matrix(int n, int m) {
    int** matrix = new int*[m];
    // std::fstream file("matrix.txt");
    string n_taxa_string = std::to_string(n);
    std::string file_name = "mat_" + n_taxa_string + ".txt";
    std::fstream file(file_name);
    std::string line;
    // std::cout<<" ***\n";
    int row=0;
    while (getline(file, line) and row < m){
        std::stringstream ss( line );                     
        std::string data;
        int col = 0;
        matrix[row] = new int[m];
        while (getline( ss, data, ' ' ) and (col<m))           
        {
            matrix[row][col]=stoi(data);
            // std::cout<<matrix[row][col]<<" ";
            col++;
            
        }
        // std::cout<<"\n";
        row++;
    }
    return matrix;
}


double** fill_matrix(int n_taxa) {
    double** matrix = new double*[n_taxa];
    string n_taxa_string = std::to_string(n_taxa);
    std::string file_name = "d_" + n_taxa_string + ".txt";
    std::fstream file(file_name);
    std::string line;
    // std::cout<<" ***\n";
    int row=0;
    while (getline(file, line) and row < n_taxa){
        std::stringstream ss( line );                     
        std::string data;
        int col = 0;
        matrix[row] = new double[n_taxa];
        while (getline( ss, data,' ' ) and (col < n_taxa))           
        {
            matrix[row][col]=stod(data);
            col++;
            // std::cout<<stod(data)<<" ";
        }
        // std::cout<<"\n";
        row++;
    }
    return matrix;
}

int get_n_taxa() {

    std::fstream file("n_taxa");
    std::string line;
    int n_taxa;
    while (getline(file, line)){
        std::stringstream ss( line );                     
        std::string data;

        while (getline( ss, data, ' ' ) )   n_taxa = stoi(data);
        }

    std::cout<<"nuuuum taxa "<<n_taxa<<std::endl;
    return n_taxa;
}

void save_mat(int* adj_mat, int mat_size){
    std::fstream myfile;

    myfile.open("../result_adj_mat.txt",std::fstream::out);

    for (int i=0; i< mat_size;i++) //This variable is for each row below the x 
    {        

        for (int j=0; j<mat_size;j++)
        {                      
            myfile << adj_mat[i*mat_size + j] << "\t";
        }
        myfile<<std::endl;
    }
    myfile.close();
}



BatchFeatures * get_features_batch_new_(double* d, int* edges, int* n_taxa, int* m, int batch_size){
        


        int tot_moves = 2 * (n_taxa[0] - 3) * (2 * n_taxa[0] - 7); //init with only the first
        int* n_moves = new int[batch_size];
        int* feat_start= new int[batch_size]; 
        int* feat_map_start= new int[batch_size];
        int* edge_start= new int[batch_size];
        int* taxa_start= new int[batch_size];

        n_moves[0] = tot_moves;
        feat_map_start[0] = 0;
        feat_start[0] = 0;
        edge_start[0] = 0;
        taxa_start[0] = 0;

        for(int b=1; b<batch_size; b++) {
            n_moves[b] = 2 * (n_taxa[b] - 3) * (2 * n_taxa[b] - 7);
            tot_moves += n_moves[b];
            feat_map_start[b] = feat_map_start[b-1] + n_moves[b-1] * 4;
            feat_start[b] = feat_start[b-1] + n_moves[b-1] * 20;
            edge_start[b] = edge_start[b-1] + (2*n_taxa[b - 1] - 3)*2;
            taxa_start[b] = taxa_start[b-1] +  n_taxa[b - 1] *  n_taxa[b - 1];
        }


        short* features_map = new short[tot_moves*4];
        double* features = new double[tot_moves*20];
        double* tree_length = new double[batch_size];

        // omp_set_num_threads(omp_get_num_procs());
        // #pragma omp parallel for schedule(static)
        for(int b=0; b < batch_size; b ++) {
            int** sparse_A = get_sparse_A_from_edge(&edges[edge_start[b]], 2*n_taxa[b] - 3, m[b]);
            
            double** D = new double*[n_taxa[b]];
            for(int i=0; i<n_taxa[b]; i++) D[i] = &d[taxa_start[b] + n_taxa[b] * i];
            // print_matrix(D, n_taxa[b], n_taxa[b]);
            tree_length[b] = feat_run(D, sparse_A, n_taxa[b], m[b], n_moves[b], &features_map[feat_map_start[b]], &features[feat_start[b]]);
            // print_features(&features[feat_start[b]], n_moves[b], 20);
            // print_features_map(&features_map[feat_map_start[b]], n_moves[b]);
            // print_matrix(sparse_A, m[b], 3);
            deleteIntMatrix(sparse_A, m[b]); delete[] D;

        }



        BatchFeatures* features_results = new BatchFeatures[1];
        features_results -> tree_length = tree_length;
        features_results -> n_rows = tot_moves;
        features_results -> n_moves = n_moves;        
        features_results -> features = features;
        features_results -> moves = features_map;

        delete[] feat_start; 
        delete[] feat_map_start;
        delete[] edge_start;
        delete[] taxa_start;

        return features_results;

    }

void free_features_batch_(BatchFeatures* feat){
    delete[] feat -> tree_length;
    delete[] feat ->n_moves;
    delete[] feat -> moves;
    delete[] feat -> features;
    feat -> tree_length = nullptr;
    feat -> n_moves = nullptr;
    feat -> moves = nullptr;
    feat -> features = nullptr;
    feat  = nullptr;
    }


int main () {
    // std::cout.precision(17);
    // std::cout<<"from main"<<std::endl;
    // int n_taxa = get_n_taxa();
    int* n_taxa = new int[3];
    n_taxa[0] = 6; n_taxa[1] = 7; n_taxa[2] = 5;

    int tot_taxa = 0; int start_taxa=0; int tot_edges; 
    for(int k=0; k<3; k++) {
        tot_taxa += n_taxa[k] * n_taxa[k];
        tot_edges += (2*n_taxa[k] - 3)*2;
    }
    int* edges = new int[tot_edges]; for(int i=0; i<tot_edges; i++) edges[i] = 0;
    double * d = new double[tot_taxa]; for(int i=0; i<tot_taxa; i++) edges[i] = 0;
    int edge_index = 0;
    for(int k=0; k<3; k++) {
        int m = (n_taxa[k] * 2) -2;
        double** D = fill_matrix(n_taxa[k]);
        // print_matrix(D, n_taxa[k], n_taxa[k]);
        int** init_adj = fill_int_matrix(n_taxa[k], m);

        for (int i =0; i  < m ; i++) {
            for(int j=i+1; j<m; j++) {
                if(init_adj[i][j] == 1) {
                    edges[edge_index] = i;  edges[edge_index + 1] = j; 
                    edge_index += 2;};
            }
        }

        for (int i =0; i  < n_taxa[k] ; i++) {
            for (int j =0; j  < n_taxa[k] ; j++) d[start_taxa + i * n_taxa[k] + j] = D[i][j];
        }
        start_taxa += n_taxa[k] * n_taxa[k];
        deleteMatrix(D, n_taxa[k]);
        deleteIntMatrix(init_adj, m);
    }

    int* m = new int[3];
    m[0] = 6*2 -2; m[1] = 7*2 -2; m[2] = 5*2 -2;
    int batch_size = 3;

    BatchFeatures* res = get_features_batch_new_(d, edges, n_taxa, m, batch_size);
    free_features_batch_(res);
    std::cout<<"concluded"<<std::endl;

    delete[] edges;
    delete[] d;
    delete[] n_taxa;
    delete[] m;

    delete[] res;

    
}
