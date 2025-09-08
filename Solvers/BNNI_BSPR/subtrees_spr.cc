
#include "subtrees_spr.h"
#include <iostream>
#include <vector>



/* Assigns values to array swapWeights
 * swapWeights[0][j][k] will be the value of removing the tree below the
 * edge whose head node has index j and reattaching it to split the edge
 * whose head has the index k
 * swapWeights[1][j][k] will be the value of removing the tree above the
 * edge whose head node has index j and reattaching it to split the edge
 * whose head has the index k */
void assign_features (node *vtest, double **A, double ***swapWeights, 
	bool ** validSwaps,  int* counter, short* features_map, 
	double* features, double** subtrees, double tree_length, double longest_branch, int n_subtrees)
{
	edge *etest, *left, *right, *sib, *par;

	etest = vtest->parentEdge;
	left = vtest->leftEdge;
	right = vtest->rightEdge;
	par = etest->tail->parentEdge;
	sib = siblingEdge (etest);
	int dist = 1;
	double branch_dist = vtest -> parentEdge -> distance;

	if (nullptr != par)
		assignDownWUp (par, vtest, sib->head, nullptr, nullptr, 0.0, 1.0, A, swapWeights, validSwaps, counter, dist, 
			features_map, features, subtrees, branch_dist, tree_length, longest_branch, n_subtrees);

	if (nullptr != sib)
		assignDownWSkew (sib, vtest, sib->tail, nullptr, nullptr, 0.0, 1.0, A, swapWeights, validSwaps, counter, dist, 
			features_map, features, subtrees, branch_dist, tree_length, longest_branch, n_subtrees);

	/* Assigns values for moving subtree rooted at vtest, starting with
	 * edge parental to tail of edge parental to vtest */

	if (nullptr != left)
	{	
		assignUpW (left, vtest, right->head, nullptr, nullptr, 0.0, 1.0, A, swapWeights, validSwaps, counter, dist, 
			features_map, features, subtrees, branch_dist, tree_length, longest_branch, n_subtrees);
		assignUpW (right, vtest, left->head, nullptr, nullptr, 0.0, 1.0, A, swapWeights, validSwaps, counter, dist, 
			features_map, features, subtrees, branch_dist, tree_length, longest_branch, n_subtrees);
	}

	return;
}

/*********************************************************/

/* Recall NNI formula: change in tree length from AB|CD split to AC|BD
 * split is proportional to D_AC + D_BD - D_AB - D_CD
 * In our case B is the tree being moved (below vtest), A is the tree
 * backwards below back, but with the vtest subtree removed, C is the
 * sibling tree of back and D is the tree above etest
 * Use va to denote the root of the sibling tree to B in the original
 * tree.
 * Please excuse the multiple uses of the same letters: A,D, etc. */
void assignDownWUp (edge *etest, node *vtest, node *va, edge *back,
	node *cprev, double oldD_AB, double coeff, double **A, double ***swapWeights, bool ** validSwaps, int* counter, int dist, 
	short* features_map, double* features, double** subtrees, double branch_dist, double tree_length, double longest_branch, int n_subtrees)
{	
	dist += 1;
	edge *par, *sib, *skew;
	double D_AC, D_BD, D_AB, D_CD;
	par = etest->tail->parentEdge;
	skew = siblingEdge(etest);
	branch_dist += etest -> distance;
	if (nullptr == back)	// first recursive call
	{
		if (nullptr == par)
			return;

		else	// start the process of assigning weights recursively
		{	
			assignDownWUp (par, vtest, va, etest, va,
						A[va->index][vtest->index], 0.5, A, swapWeights, validSwaps, counter, dist, 
						features_map, features, subtrees, branch_dist, tree_length, longest_branch, n_subtrees);
			assignDownWSkew (skew, vtest, va, etest, va,
						A[va->index][vtest->index], 0.5, A, swapWeights, validSwaps, counter, dist, 
						features_map, features, subtrees, branch_dist, tree_length, longest_branch, n_subtrees);
		}
	}
	else	// second or later recursive call
	{
		sib = siblingEdge (back);
		D_BD = A[vtest->index][etest->head->index];		// straightforward
		D_CD = A[sib->head->index][etest->head->index];	// this one too
		D_AC = A[sib->head->index][back->head->index]
			+ coeff*(A[sib->head->index][va->index]
			- A[sib->head->index][vtest->index]);
		D_AB = 0.5 * (oldD_AB + A[vtest->index][cprev->index]);
		swapWeights[0][vtest->index][etest->head->index] = swapWeights[0][vtest->index][back->head->index]
			+ (D_AC + D_BD - D_AB - D_CD);
		
		validSwaps[vtest->index][etest->head->index] = true;
		if(dist == 3) {
			if (not (validSwaps[va->index][sib->head->index]
					or validSwaps[sib->head->index][vtest->index])) {
						assign_features_map(features_map, *counter, 
						  					vtest -> parentEdge -> tail -> mat_index, vtest -> parentEdge -> head -> mat_index,
											etest -> head -> mat_index, etest -> tail -> mat_index); // below vtest, above etest
						assign_features_to_mat(features, subtrees, A, *counter, tree_length, longest_branch, 
										vtest->parentEdge->distance, etest->distance, dist, branch_dist, swapWeights[0][vtest->index][etest->head->index], oldD_AB,
										back->head->mat_index - 1, vtest->mat_index - 1, sib->head->mat_index - 1, etest->head->mat_index + n_subtrees - 1);
						*counter = *counter + 1;
					}
			// std::cout<<vtest->parentEdge->tail->mat_index<<","<<vtest->parentEdge->head->mat_index<<"  "<<
			// etest->head->mat_index<<","<<etest->tail->mat_index<<"   DU"<< "   "<<dist<< "  "<<  (validSwaps[sib->head->index][vtest->index]
			// 		or validSwaps[va->index][sib->head->index])<<std::endl;
		}
        else {
			assign_features_map(features_map, *counter, 
					vtest -> parentEdge -> tail -> mat_index, vtest -> parentEdge -> head -> mat_index,
					etest -> head -> mat_index, etest -> tail -> mat_index); // below vtest, above etest
				assign_features_to_mat(features, subtrees, A, *counter, tree_length, longest_branch, 
						vtest->parentEdge->distance, etest->distance, dist, branch_dist, swapWeights[0][vtest->index][etest->head->index], oldD_AB,
						back->head->mat_index - 1, vtest->mat_index - 1, sib->head->mat_index - 1, etest->head->mat_index + n_subtrees - 1);
			*counter = *counter + 1;

		}
		// std::cout<<vtest->parentEdge->tail->mat_index<<","<<vtest->parentEdge->head->mat_index<<"  "<<
		// etest->head->mat_index<<","<<etest->tail->mat_index<<"   DU"<< "   "<<dist<<std::endl;

		if (nullptr != par)
		{
			assignDownWUp (par, vtest, va, etest, sib->head,
								D_AB, 0.5 * coeff, A, swapWeights, validSwaps, counter, dist, 
								features_map, features, subtrees, branch_dist, tree_length, longest_branch, n_subtrees);
			assignDownWSkew (skew, vtest, va, etest, sib->head,
								D_AB, 0.5 * coeff, A, swapWeights, validSwaps, counter, dist, 
								features_map, features, subtrees, branch_dist, tree_length, longest_branch, n_subtrees);
		}
	}

	return;
}

/*********************************************************/

void assignDownWSkew (edge *etest, node *vtest, node *va, edge *back,
	node *cprev, double oldD_AB, double coeff, double **A, double ***swapWeights, bool ** validSwaps, int* counter, int dist, short* features_map, 
	double* features, double** subtrees, double branch_dist, double tree_length, double longest_branch, int n_subtrees)
{
	/* same general idea as assignDownWeights,
	 * except needing to keep track of things a bit differently */
	dist += 1;
	branch_dist += etest -> distance;
	edge *par, *left, *right;
	/* par here = sib before
	 * left, right here = par, skew before */

	double D_AB, D_CD, D_AC, D_BD;
	/* B is subtree being moved - below vtest
	 * A is subtree remaining fixed - below va, unioned with all trees already passed by B
	 * C is subtree being passed by B, in this case above par
	 * D is subtree below etest, fixed on other side */

	par = etest->tail->parentEdge;
	left = etest->head->leftEdge;
	right = etest->head->rightEdge;
	if (nullptr == back)
	{
		if (nullptr == left)
			return;

		else
		{
			assignDownWDown (left, vtest, va, etest, etest->tail,
					A[vtest->index][etest->tail->index], 0.5, A, swapWeights, validSwaps, counter, dist, 
					features_map, features, subtrees, branch_dist, tree_length, longest_branch, n_subtrees);
			assignDownWDown (right, vtest, va, etest, etest->tail,
					A[vtest->index][etest->tail->index], 0.5, A, swapWeights, validSwaps, counter, dist, 
					features_map, features, subtrees, branch_dist, tree_length, longest_branch, n_subtrees);
		}
	}
	else
	{
		D_BD = A[vtest->index][etest->head->index];
		D_CD = A[par->head->index][etest->head->index];
		D_AC = A[back->head->index][par->head->index] +
			coeff * (A[va->index][par->head->index] -
			A[vtest->index][par->head->index]);
		D_AB = 0.5 * (oldD_AB + A[vtest->index][cprev->index]);
		swapWeights[0][vtest->index][etest->head->index] =
			swapWeights[0][vtest->index][back->head->index] +
			(D_AC + D_BD - D_AB - D_CD);
        
		validSwaps[vtest->index][etest->head->index] = true;
		if(dist == 3 ) {
			if (not (validSwaps[va->index][par->head->index]
					or validSwaps[etest->head->index][vtest->index])) {
						assign_features_map(features_map, *counter, 
											vtest -> parentEdge -> tail -> mat_index, vtest -> parentEdge -> head -> mat_index,
											etest -> tail -> mat_index, etest -> head -> mat_index); // below vtest, below etest
						assign_features_to_mat(features, subtrees, A, *counter, tree_length, longest_branch, 
										vtest->parentEdge->distance, etest->distance, dist, branch_dist, swapWeights[0][vtest->index][etest->head->index], oldD_AB,
										va->mat_index - 1, vtest->mat_index - 1, par->head->mat_index + n_subtrees - 1, etest->head->mat_index - 1);
						*counter = *counter + 1;
					}
			// std::cout<<vtest->parentEdge->tail->mat_index<<","<<vtest->parentEdge->head->mat_index<<"  "<<
			// etest->tail->mat_index<<","<<etest->head->mat_index<<"   DS"<< "   "<<dist<< "  "<<  (validSwaps[va->index][par->head->index]
			// 		or validSwaps[etest->head->index][vtest->index])<<std::endl;
		}
        else {
			assign_features_map(features_map, *counter, 
								vtest -> parentEdge -> tail -> mat_index, vtest -> parentEdge -> head -> mat_index,
								etest -> tail -> mat_index, etest -> head -> mat_index); // below vtest, below etest
			assign_features_to_mat(features, subtrees, A, *counter, tree_length, longest_branch, 
				vtest->parentEdge->distance, etest->distance, dist, branch_dist, swapWeights[0][vtest->index][etest->head->index], oldD_AB,
				va->mat_index - 1, vtest->mat_index - 1, par->head->mat_index + n_subtrees - 1, etest->head->mat_index - 1);
			*counter = *counter + 1;

		}
			// std::cout<<vtest->parentEdge->tail->mat_index<<","<<vtest->parentEdge->head->mat_index<<"  "<<
			// etest->tail->mat_index<<","<<etest->head->mat_index<<"   DS"<< "   "<<dist<<std::endl;

		if (nullptr != left)
		{
			assignDownWDown (left, vtest, va, etest, etest->tail,
				D_AB, 0.5 * coeff, A, swapWeights, validSwaps, counter, dist, 
				features_map, features, subtrees, branch_dist, tree_length, longest_branch, n_subtrees);
			assignDownWDown (right, vtest, va, etest, etest->tail,
				D_AB, 0.5 * coeff, A, swapWeights, validSwaps, counter, dist, 
				features_map, features, subtrees, branch_dist, tree_length, longest_branch, n_subtrees);
		}
	}

	return;
}

/*********************************************************/

void assignDownWDown (edge *etest, node *vtest, node *va, edge *back,
	node *cprev, double oldD_AB, double coeff, double **A, double ***swapWeights, bool ** validSwaps, int* counter, int dist, short* features_map, 
	double* features, double** subtrees, double branch_dist, double tree_length, double longest_branch, int n_subtrees)
{
	/* again the same general idea */
	dist += 1;
	branch_dist += etest -> distance;
	edge *sib, *left, *right;
	/* sib here = par in assignDownWeightsSkew
	 * rest is the same as assignDownWeightsSkew */

	double D_AB, D_CD, D_AC, D_BD;
	/* B is below vtest, A is below va unioned with all trees already passed by B
	 * C is subtree being passed - below sib
	 * D is tree below etest */

	sib = siblingEdge (etest);
	left = etest->head->leftEdge;
	right = etest->head->rightEdge;
	D_BD = A[vtest->index][etest->head->index];
	D_CD = A[sib->head->index][etest->head->index];
	D_AC = A[sib->head->index][back->head->index] +
		coeff * (A[sib->head->index][va->index] -
		A[sib->head->index][vtest->index]);
	D_AB = 0.5 * (oldD_AB + A[vtest->index][cprev->index]);
	swapWeights[0][vtest->index][etest->head->index] =
		swapWeights[0][vtest->index][back->head->index] +
		( D_AC + D_BD - D_AB - D_CD);

	validSwaps[vtest->index][etest->head->index] = true;
	if(dist == 3 ) {
		if (not validSwaps[etest->head->index][vtest->index]) {
			assign_features_map(features_map, *counter, 
				vtest -> parentEdge -> tail -> mat_index, vtest -> parentEdge -> head -> mat_index,
				etest -> tail -> mat_index, etest -> head -> mat_index); // below vtest, below etest
			assign_features_to_mat(features, subtrees, A, *counter, tree_length, longest_branch, 
				vtest->parentEdge->distance, etest->distance, dist, branch_dist, swapWeights[0][vtest->index][etest->head->index], oldD_AB,
				va->mat_index - 1, vtest->mat_index - 1, sib->head->mat_index - 1, etest->head->mat_index - 1);
			*counter = *counter + 1;

		}
			// std::cout<<vtest->parentEdge->tail->mat_index<<","<<vtest->parentEdge->head->mat_index<<"  "<<
			// etest->tail->mat_index<<","<<etest->head->mat_index<<"   DD"<< "   "<<dist<<"   "<<validSwaps[etest->head->index][vtest->index]<<std::endl;
	}
	
	else
	{
		assign_features_map(features_map, *counter, 
			vtest -> parentEdge -> tail -> mat_index, vtest -> parentEdge -> head -> mat_index,
			etest -> tail -> mat_index, etest -> head -> mat_index); // below vtest, below etest	
		assign_features_to_mat(features, subtrees, A, *counter, tree_length, longest_branch, 
			vtest->parentEdge->distance, etest->distance, dist, branch_dist, swapWeights[0][vtest->index][etest->head->index], oldD_AB,
			va->mat_index - 1, vtest->mat_index - 1, sib->head->mat_index - 1, etest->head->mat_index - 1);
		*counter = *counter + 1;

		// std::cout<<dist <<"   " << validSwaps[etest->head->index][vtest->index]<<std::endl;
	}
			// std::cout<<vtest->parentEdge->tail->mat_index<<","<<vtest->parentEdge->head->mat_index<<"  "<<
		// etest->tail->mat_index<<","<<etest->head->mat_index<<"   DD"<< "   "<<dist<<std::endl;

	if (nullptr != left)
	{
		assignDownWDown (left, vtest, va, etest, sib->head, D_AB,
			0.5 * coeff, A, swapWeights, validSwaps, counter, dist, 
			features_map, features, subtrees, branch_dist, tree_length, longest_branch, n_subtrees);
		assignDownWDown (right, vtest, va, etest, sib->head, D_AB,
			0.5 * coeff, A, swapWeights, validSwaps, counter, dist, 
			features_map, features, subtrees, branch_dist, tree_length, longest_branch, n_subtrees);
	}

	return;
}

/*********************************************************/

void assignUpW (edge *etest, node *vtest, node *va, edge *back,
	node *cprev, double oldD_AB, double coeff, double **A, double ***swapWeights, bool ** validSwaps, int* counter, int dist, short* features_map, 
	double* features, double** subtrees, double branch_dist, double tree_length, double longest_branch, int n_subtrees)
{
	/* SPR performed on tree above vtest...
	 * same idea as above, with appropriate selections of edges and nodes */
	dist += 1;
	branch_dist += etest -> distance;
	edge *sib, *left, *right;
	double D_AB, D_CD, D_AC, D_BD;
	/* B is above vtest, A is other tree below vtest unioned with trees in path to vtest ---HERE PROBABLY A MISTAKE, A is below cprev
	 * sib is tree C being passed by B (--C IS BELOW sib)
	 * D is tree below etest */

	sib = siblingEdge (etest);
	left = etest->head->leftEdge;
	right = etest->head->rightEdge;
	if (nullptr == back)	/* first recursive call */
	{
		if (nullptr == left)
			return;

		else	/* start the process of assigning weights recursively */
		{
			assignUpW (left, vtest, va, etest, va,
				A[va->index][vtest->index], 0.5, A, swapWeights, validSwaps, counter, dist, 
				features_map, features, subtrees, branch_dist, tree_length, longest_branch, n_subtrees);
			assignUpW (right, vtest, va, etest, va,
				A[va->index][vtest->index], 0.5, A, swapWeights, validSwaps, counter, dist, 
				features_map, features, subtrees, branch_dist, tree_length, longest_branch, n_subtrees);
		}
	}
	else	/* second or later recursive call */
	{
		D_BD = A[vtest->index][etest->head->index];
		D_CD = A[sib->head->index][etest->head->index];
		D_AC = A[back->head->index][sib->head->index] +
			coeff * (A[va->index][sib->head->index] -
			A[vtest->index][sib->head->index]);
		D_AB = 0.5 * (oldD_AB + A[vtest->index][cprev->index]);
		swapWeights[1][vtest->index][etest->head->index] =
			swapWeights[1][vtest->index][back->head->index] +
			(D_AC + D_BD - D_AB - D_CD);
        
		validSwaps[vtest->index][etest->head->index] = true;
		if(dist == 3) {
			if (not validSwaps[etest->head->index][vtest->index]) {
				assign_features_map(features_map, *counter, 
					vtest -> parentEdge -> head -> mat_index, vtest -> parentEdge -> tail -> mat_index,
					etest -> tail -> mat_index, etest -> head -> mat_index); // above vtest, below etest		
				assign_features_to_mat(features, subtrees, A, *counter, tree_length, longest_branch, 
					vtest->parentEdge->distance, etest->distance, dist, branch_dist, swapWeights[1][vtest->index][etest->head->index], oldD_AB,
					cprev->mat_index - 1, vtest->mat_index + n_subtrees - 1, sib->head->mat_index - 1, etest->head->mat_index - 1);		
				*counter = *counter + 1;
			}
			// std::cout<<vtest->parentEdge->head->mat_index<<","<<vtest->parentEdge->tail->mat_index<<"  "<<
			// etest->tail->mat_index<<","<<etest->head->mat_index<<"   U"<< "   "<<dist<<"  "<<
			// validSwaps[vtest->index][vtest->parentEdge->head->mat_index]<<std::endl;
		}
        else {
			assign_features_map(features_map, *counter, 
								vtest -> parentEdge -> head -> mat_index, vtest -> parentEdge -> tail -> mat_index,
								etest -> tail -> mat_index, etest -> head -> mat_index); // above vtest, below etest	
			assign_features_to_mat(features, subtrees, A, *counter, tree_length, longest_branch, 
				vtest->parentEdge->distance, etest->distance, dist, branch_dist, swapWeights[1][vtest->index][etest->head->index], oldD_AB,
				cprev->mat_index - 1, vtest->mat_index + n_subtrees - 1, sib->head->mat_index - 1, etest->head->mat_index - 1);		
			*counter = *counter + 1;
		

		}
			// std::cout<<vtest->parentEdge->head->mat_index<<","<<vtest->parentEdge->tail->mat_index<<"  "<<
			// etest->tail->mat_index<<","<<etest->head->mat_index<<"   U"<< "   "<<dist<<std::endl;
		if (nullptr != left)
		{
			assignUpW (left, vtest, va, etest, sib->head, D_AB,
				0.5 * coeff, A, swapWeights, validSwaps, counter, dist, 
				features_map, features, subtrees, branch_dist, tree_length, longest_branch, n_subtrees);
			assignUpW (right, vtest, va, etest, sib->head, D_AB,
				0.5 * coeff, A, swapWeights, validSwaps, counter, dist, 
				features_map, features, subtrees, branch_dist, tree_length, longest_branch, n_subtrees);
		}
	}

	return;
}




void assign_features_map(short* features_map, int counter, int from_1, int from_2, int to_1, int to_2){
	features_map[counter*4] = from_1;
	features_map[counter*4 + 1] = from_2;
	features_map[counter*4 + 2] = to_1;
	features_map[counter*4 + 3] = to_2;

}



void assign_features_to_mat(double* features, double** subtrees, double** A, int counter, double tree_length, double longest_branch, 
					double length_a, double length_d,  int dist, double branch_dist, double new_length, double oldD_AB, 
					int a, int b, int c, int d) {

	features[counter * 20] = tree_length;
	features[counter* 20 + 1] = longest_branch;
	features[counter* 20 + 2] = length_a;
	features[counter* 20 + 3] = length_d;
	features[counter* 20 + 4] = dist;
	features[counter* 20 + 5] = branch_dist;
	// dist_ab, new_length, *a_info, *b_info, *c_info, *d_info
	features[counter* 20 + 6] = oldD_AB;
	features[counter* 20 + 7] = new_length;
	features[counter* 20 + 8] = subtrees[a][0];
	features[counter* 20 + 9] = subtrees[a][2];
	features[counter* 20 + 10] = subtrees[a][1];
	features[counter* 20 + 11] = subtrees[b][0];
	features[counter* 20 + 12] = subtrees[b][2];
	features[counter* 20 + 13] = subtrees[b][1];
	features[counter* 20 + 14] = subtrees[c][0];
	features[counter* 20 + 15] = subtrees[c][2];
	features[counter* 20 + 16] = subtrees[c][1];
	features[counter* 20 + 17] = subtrees[d][0];
	features[counter* 20 + 18] = subtrees[d][2];
	features[counter* 20 + 19] = subtrees[d][1];
	// std::cout<<counter<<std::endl;

}

/*********************************************************/