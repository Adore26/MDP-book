obs = function(matrice){
  I = nrow(matrice)
  J = ncol(matrice)
  cat(rep("=======" , 2*J) , "\n", sep = "")
  for(i in 1:I){
    for(j in 1:J){
      cat(matrice[i , j] , "\t| \b \t" , sep = "" )
    }
    cat("\n" , rep("-------" , 2*J) , "\n", sep = "")
  }
}
require(plot3D)
actions = list(c(0 , -1) ,  # left
              c(0 , +1) , #right
              c(-1 , 0) , #up
              c(+1 , 0))  #down
R = matrix(c(0 , 0 , 1 , 0 , 3 , 5 ,
             -10 , 0 , 2 , 1 , 4 , -6, 
             2 ,  1 , 0 , 2 , 3 , 4,
             100 , 0 , 0 , 1 , 10 , 0) , nrow = 4 , byrow  = T)
size_array = runif(nrow(matrice)*ncol(matrice)*length(actions))
Q_table = array(0 , 
                dim = c(nrow(R) , ncol(R) , length(actions)))

N_iterations = 500
Episode_L = 10
eps = seq(from = 1  , to = .08 , length = N_iterations)
for(n in 1:N_iterations){
  #browser()
  epsilon = eps[n]
  state = c(1 , 1)
  t = 0
  done = FALSE
  while(!done & (t <= Episode_L) ){
    if(runif(1) < epsilon){
      act = sample(c(1:4) , 1)
    }else{
      act = which.max(Q_table[state[1] , state[2] , ])
    }
    new_state = state + actions[[act]]  # <>
    if( (new_state[1] < 1) | (new_state[1] > nrow(R)) ){
      new_state = state
    }
    if((new_state[2] < 1) | new_state[2] > ncol(R)){
      new_state = state
    }
    reward = R[new_state[1] , new_state[2]]
    if( ( reward == -10) | (reward == +10)){
      Q_table[state[1] , state[2] , act] = Q_table[state[1] , state[2] , act] + 
        0.9*( reward - Q_table[state[1] , state[2] , act])
      break
      done = TRUE
    }
    # update step
    Q_table[state[1] , state[2] , act] = Q_table[state[1] , state[2] , act] + 
      0.9*( reward + max(Q_table[new_state[1] , new_state[2] , ])  - Q_table[state[1] , state[2] , act])
    state = new_state
    t = t + 1
  }
}

apply(Q_table , MARGIN = c(1 , 2) , FUN = which.max)

#creation du tableau 3d
vect = expand.grid(c(1:nrow(R)) , c(1:ncol(R)) , c(1:length(actions)))
Q = apply(vect , MARGIN = 1 , FUN = function(x){return(Q_table[x[1] , x[2] , x[3]])})
VALEUR = cbind(vect , Q)

points3D(VALEUR[ , 1] , VALEUR[ , 2] , VALEUR[ , 3] , type = "p")

image3D = function(Q_table , ...){  #type = 'p'or 'b'  pch =  , cex , bg
  #browser()
  d = dim(Q_table)
  vect = expand.grid(c(1:d[1]) , c(1:d[2]) , c(1:d[3]))
  Q = apply(vect , MARGIN = 1 , FUN = function(x){return(Q_table[x[1] , x[2] , x[3]])})
  Q_normalized = (Q - min(Q))/(max(Q) - min(Q))  # normalisena
  points3D(vect[ , 1] , vect[ , 2] , vect[ , 3]  , zlab = "actions" , ...)
}







I = ncol(matrice)
cat(rep("=" , I*2) , "\n", sep = " ")


obs(mat)
