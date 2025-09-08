#ifndef SUBTREES_SPR_H_
#define SUBTREES_SPR_H_

#include "bme_f.h"
#include "traverse.h"
#include <vector>

// #include "newick.h"
// #include "inputs.h"


void assign_features (node *vtest, double **A, double ***swapWeights, bool **validSwaps, int* counter, 
	short* features_map, double* features, double** subtrees, double tree_length, double longest_branch, int n_subtrees);
void assignDownWUp (edge *etest, node *vtest, node *va, edge *back,
	node *cprev, double oldD_AB, double coeff, double **A, double ***swapWeights, bool **validSwaps, int* counter, int dist, 
	short* features_map, double* features, double** subtrees, double branch_dist, double tree_length, double longest_branch, int n_subtrees);
void assignDownWSkew (edge *etest, node *vtest, node *va, edge *back,
	node *cprev, double oldD_AB, double coeff, double **A, double ***swapWeights, bool **validSwaps, int* counter, int dist, 
	short* features_map, double* features, double** subtrees, double branch_dist, double tree_length, double longest_branch, int n_subtrees);
void assignDownWDown (edge *etest, node *vtest, node *va, edge *back,
	node *cprev, double oldD_AB, double coeff, double **A, double ***swapWeights, bool **validSwaps, int* counter, int dist, 
	short* features_map, double* features, double** subtrees, double branch_dist, double tree_length, double longest_branch, int n_subtrees);
void assignUpW (edge *etest, node *vtest, node *va, edge *back, node *cprev,
	double oldD_AB, double coeff, double **A, double ***swapWeights, bool **validSwaps, int* counter, int dist, 
	short* features_map, double* features, double** subtrees, double branch_dist, double tree_length, double longest_branch, int n_subtrees);

void assign_features_map(short* features_map, int counter, int from_1, int from_2, int to_1, int to_2);
void assign_features_to_mat(double* features, double** subtrees, double** A, int counter, double tree_length, double longest_branch, 
					double length_a, double length_d,  int dist, double branch_dist, double new_length, double oldD_AB, 
					int a, int b, int c, int d);

// void SPRsplitEdge (edge *e, edge *p, edge *d);
// void SPRDownShift (node *v, edge *e);
// void SPRUpShift (node *vmove, edge *esplit);
// void SPRTopShift (node *vmove, edge *esplit, int UpOrDown);

#endif /*SUBTREES_SPR_H_*/