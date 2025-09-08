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



BatchFeatures * get_features_batch_new_(double* d, int* edges, int* n_taxa, int* m, int batch_size, bool nni_repetitions){
        


        int tot_moves=2 * (n_taxa[0] - 3) * (2 * n_taxa[0] - 7);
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
            feat_map_start[b] = feat_map_start[b-1] + n_moves[b] * 4;
            feat_start[b] = feat_start[b-1] + n_moves[b] * 20;
            edge_start[b] = edge_start[b-1] + (2*n_taxa[b - 1] - 3)*2;
            taxa_start[b] = taxa_start[b-1] +  taxa_start[b - 1] *  taxa_start[b - 1];
        }

         //da sistemare 
        short* features_map = new short[tot_moves*4];
        double* features = new double[tot_moves*20];
        double* tree_length = new double[batch_size];

        for(int b=0; b < batch_size; b ++) {
            int** sparse_A = get_sparse_A_from_edge(&edges[edge_start[b]], (2*n_taxa[b] - 3)*2, m[b]);
            double** D;
            for(int i=0; i<n_taxa[b]; i++) D[i] = &d[taxa_start[b] + n_taxa[b] * i];
            tree_length[b] = feat_run(D, sparse_A, n_taxa[b], m[b], n_moves[b], &features_map[feat_map_start[b]], &features[feat_start[b]]);

        }


        // int feat_size;
        // if (not nni_repetitions) feat_size = (2 * n_taxa[0] - 6) * (2 * n_taxa[0] - 7);
        // else feat_size = (2 * n_taxa[0] - 6) * (2 * n_taxa[0] - 7) + 2 * (n_taxa[0] - 3) * 3;
        // int feat_size_tree;

        // for(int b=1; b < batch_size; b ++) {
        //     edge_start_idx[b] = edge_start_idx[b - 1] + (2*n_taxa[b] - 3)*2;
        //     d_start_idx[b] = d_start_idx[b - 1] + n_taxa[b] * n_taxa[b];
        //     feat_size_tree = (2 * n_taxa[b] - 6) * (2 * n_taxa[b] - 7);
        //     if(nni_repetitions) feat_size_tree += 2 * (n_taxa[b] - 3) * 3;
        //     feat_start_idx[b] = feat_start_idx[b - 1] + feat_size_tree;
        //     feat_size += feat_size_tree;
        // }
        

        // int* n_moves_vect = new int[batch_size];
        // double* tree_length = new double[batch_size];
        // double * feat = new double[feat_size * 20];
        // short * feat_map = new short[feat_size * 4];


        BatchFeatures* features_results = new BatchFeatures[1];
        // features_results -> tree_length = tree_length;
        // features_results -> n_rows = feat_size;
        // features_results -> n_moves = n_moves_vect;        
        // features_results -> features = feat;
        // features_results -> moves = feat_map;

        return features_results;

    }


int main () {
    // std::cout.precision(17);
    // std::cout<<"from main"<<std::endl;
    // int n_taxa = get_n_taxa();
    int n_taxa = 100;

    int m = (n_taxa * 2) -2;
    double** D = fill_matrix(n_taxa);
    double * d = new double[n_taxa * n_taxa];
    int** init_adj = fill_int_matrix(n_taxa, m);

    std::vector<std::tuple<int, int>> edge_idxs;

    for (int i =0; i  < m ; i++) {
        for(int j=i+1; j<m; j++) {
            if(init_adj[i][j] == 1) edge_idxs.push_back(std::tuple<int, int> (i, j));
        }
    }
    for (int i =0; i  < n_taxa ; i++) {
        for (int j =0; j  < n_taxa ; j++) d[i * n_taxa + j] = D[i][j];
    }

    double * feat = new double[(2 * n_taxa - 6) * (2 * n_taxa - 7) * 20];
    short * feat_map = new short[(2 * n_taxa - 6) * (2 * n_taxa - 7) * 4];
    clock_t start, end;
    start = clock();
    Ftree tree(d, n_taxa, m, edge_idxs, feat, feat_map);
    end = clock();
    // std::cout<<tree.level<<std::endl;
    double  my_features_time= double(end - start) / double(CLOCKS_PER_SEC);

    
    start = clock();
    int nni_count;
    int spr_count;
    int n_moves = 2 * (n_taxa - 3) * (2 * n_taxa - 7);
    short* features_map = new short[n_moves*4];
    double* features = new double[n_moves*20];  

    int **sparse_A;
	sparse_A = get_sparse_A(init_adj, m);
    feat_run(D, sparse_A, n_taxa, m, n_moves, features_map, features);
    end = clock();
    

    int max_steps = 2;
    std::vector<double> spr_vals = std::vector<double> ();

    //compute_features(D, init_adj,solution_mat, n_taxa, m, obj_val, max_steps, spr_vals);

    double fastme_feat_time = double(end - start) / double(CLOCKS_PER_SEC);
    std::cout << "new feat time : "<< fastme_feat_time<< "   old feat time:" << my_features_time << std::endl;
    // save_mat(solution_mat, m);

    for(int i=0; i<n_taxa; i++){
        delete[] D[i];
    }

    for(int i=0; i<m; i++){
        delete[] init_adj[i];
    }

    delete[] D; delete[] init_adj; delete [] d;
    std::cout<<"done"<<std::endl;

    delete[] tree.features;
    delete[] tree.features_map;
    delete[] features_map;
    delete[] features;
    
}
