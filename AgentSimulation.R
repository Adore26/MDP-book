setwd("~/PROJET MASTER ABY/code interessant")
source("NEURALNETPOSTDECISION.R")
require(lubridate)
############################DVD AGENT###############################################
dimensions = 20


# BIZARRE MANOME 1 ABY SATRIA OLD POST ZANY 0 POURQUOI?
# TOus les POIds LASa 0. de nohon'izay ny output gale ? Biais farany iny
# ce ui implique que vhat = l'action qui maximise seulement Reward prsent. donc xt = 0
# comment r?soudre ce probl?e de z?ro dan mes neurones??
Phi = function(state , M = dimensions){
  v = sapply(X = 1:M , 
             FUN = function(m){ cos(m*pi*state[1]/M) })  #2*abs(cos(m*pi*state[1]/dimensions))
  return(c(v , state[2]))
}
actions = seq(from = 0  , to = 100 , by = 1)
net = NeuralNetwork(layer_dims = c(dimensions + 1 , 200 , 200 , 200 ,  1) , 
                    hidden_layer_act = list( "relu" , "relu" , "relu") , 
                    output_layer_act = "linear" ,
                    lambd = 2. , 
                    learning_rate = 0.002)
net2 = NeuralNetwork(layer_dims = c(dimensions + 1 , 200 , 200 , 200 ,  1) , 
                     hidden_layer_act = list( "relu" , "relu"  , "relu") , 
                     output_layer_act = "linear" ,
                     lambd = 2. , 
                     learning_rate = 0.002)
a = Agent(n_actions = actions , nn = net , fixed_nn = net2 , epsilon = 1.0 , 
          batch_size = 200 , seuil = 600 , mem_size = 1000 , 
          eps_dec = 5e-4 , eps_min = .05 , input_dims = dimensions + 1)


N.iter = 20000
#TIME = 50
cout = NULL
pb = txtProgressBar(min = 0 , 
                    max = N.iter , 
                    style = 3 , 
                    width = 50 , 
                    char = "=")
reward_per_iterations = NULL
Cost_per_iterations = NULL
actions_per_iterations = NULL



for(i in 1:N.iter){
  t = 0
  state = c(sample(seq(from = 8 , to = 12 , by = 1) , 1 ) , 1)
  done = FALSE
  history = NULL
  reward_history = NULL
  action_history = NULL
  a_intermediaire = a@nn
  state_initial = state
  while((!done) ){
    browser()
    l = choose_action(a , state  , MDP_DVD , ftn = Phi)
    act = l$act
    v.hat = l$v.hat
    post_state = l$post_state
    done = l$done
    new_state = l$new_state
    r = l$Reward
    #r = new_state[1] - state[1]
    reward_history = c(reward_history , r)
    action_history = c(action_history , act)
    #obs = MDP(state , act)
    if(t > 0){
      a = store_transition(a , old_post , r , post_state , done , ftn = Phi) 
      #a , old_post , r , post_state , done , ftn = Phi
      if(i%%4 == 0){
       slot(a , "fixed_nn") = a_intermediaire 
      }
      l = learn(a)
      a = l[["object"]]
      cout = l[["cout"]]
      history = c(history , cout)
    }
    old_post = post_state
    state = new_state
    t = t + 1
    cat(sprintf("\r cout: %.6f | act: %.0f | time: %1.f | iter: %.0f | epsilon: %.5f"  , 
                cout , act , t , i , a@epsilon ))
  }
  state_final = state
  #r = state_final[1] - state_initial[1]
  actions_per_iterations = c(actions_per_iterations , action_history)
  reward_per_iterations = c(reward_per_iterations , mean(reward_history) )
  Cost_per_iterations = c(Cost_per_iterations , mean(history))
  setTxtProgressBar(pb , i)
}
close(pb) 
par(mfrow = c(1 , 1))
plot(Cost_per_iterations , col = "blue" , type = "l" , lwd = 2 , 
     ylab = "cout par it?rations" , 
     xlab = "it?rations")
index = seq(from = 1 , to = length(reward_per_iterations) , by = 100)
plot(reward_per_iterations[index] , col = "red"  , type = "l")
hist(actions_per_iterations , 
     col = "green" )

X = apply(rbind(seq(from = 0 , to = 100 , by = 1) , 1) , 
          MARGIN = 2 , FUN = Phi)
Y = forward(a@nn , X)
plot(Y$AL[1 , ] , type = "l" , col = "red")
a@nn@parameters$b4
par(mfrow = c(1 , 1))
boxplot(a@nn@parameters$W1)


par(mfrow = c(1 , 1))
Y = forward(a@nn , a@old_post)
Y = as.vector(Y$AL)
Y_hat = as.vector(a@v_hat)
diff = Y - Y_hat
boxplot(diff , main = "diff?rence entre V post d?cision et Valeur estimer")



## Simulation 

state = c(sample(seq(from = 15, to = 22 , by = 1) , 1 ) , 1)
done = FALSE
history = NULL
Cout = NULL
action = NULL
STATE = c(state[1])
POST_STATE = NULL
#a_intermediaire = a@nn
#state_initial = state
while(!done){
  slot(a , "epsilon") = 0
  l = choose_action(a , state  , MDP_DVD , ftn = Phi)
  act = l$act
  action = c(action , act)
  POST_STATE = c(POST_STATE , act + state[1])
  obs = MDP_DVD(state , act)
  done = obs$done
  Cout  = c(Cout , obs$profit)
  state = l$new_state
  STATE = c(STATE , state[1])
  slot(a , "epsilon") = .05
}

par(mfrow = c(2 , 1))
plot(STATE , type = "h" , col = "green" , lwd = 3 , xlab = "semaine" , 
     ylab = "nombre de DVD" , ylim = c(0 , max(STATE) + 8))
lines(POST_STATE , type = "h" , col = "red" , lty = 3)
legend(2 , 20 , 
       legend = c("S(t)" , 
                  "S^x(t)") , 
       col = c("green" , "red") , lty = 3)
plot(cumsum(Cout) , type = "l" , col = "red" , xlab = "semaine" , 
     ylab = "profit cumul?")
lines(Cout , type = "h" , col = "red")



# lasa tsara, ptetr du we ps ambony be nohon pp??
save.image(file = "GAMBLER.RData")

STATE

##########################TUMOR AGENT###########################

options(error = debug)
require(lubridate)
#recover(error)
dimensions = 4
Phi = function(state , m = 10 , n = 10 , HORIZON = 6 , NORMALIZE = 1){
  X_max = c(1 , m , n , HORIZON)
  X_min = c(0 , 0 , 0 , 1)
  state_norm = (state - X_min)/(X_max - X_min)*NORMALIZE
  return(state_norm)
}
m = 10 ; n = 10
actions = c(1 , 2 , 4)

net = NeuralNetwork(layer_dims = c(dimensions , 200 , 200 , 200 ,  1) , 
                    hidden_layer_act = list( "relu" , "relu" , "relu") , 
                    output_layer_act = "linear" ,
                    lambd = 1. , 
                    learning_rate = 0.002)
net2 = NeuralNetwork(layer_dims = c(dimensions , 200 , 200 , 200 ,  1) , 
                     hidden_layer_act = list( "relu" , "relu"  , "relu") , 
                     output_layer_act = "linear" ,
                     lambd = 1. , 
                     learning_rate = 0.002)
a = Agent(n_actions = actions , nn = net , fixed_nn = net2 , epsilon = 1.0 , 
          batch_size = 200 , seuil = 600 , mem_size = 1000 , 
          eps_dec = 5e-4 , eps_min = .05 , input_dims = dimensions)

N.iter = 20000
pb = txtProgressBar(min = 0 , 
                    max = N.iter , 
                    style = 3 , 
                    width = 50 , 
                    char = "=")
reward_per_iterations = NULL
Cost_per_iterations = NULL
actions_per_iterations = NULL
cout = NULL 
for(i in 1:N.iter){
  t = 0
  state = c( sample(c(0 , 1) , size = 1) , sample(c(0:m) , size = 1) , sample(c(0:n) , size = 1) , 1)
  done = FALSE
  history = NULL
  reward_history = NULL
  action_history = NULL
  a_intermediaire = a@nn
  state_initial = state
  while((!done) ){
    l = choose_action(a , state  , MDP_Cancer2 , ftn = Phi)
    act = l$act
    v.hat = l$v.hat
    post_state = l$post_state
    done = l$done
    new_state = l$new_state
    r =   Rew(state[2] , state[3])  #l$Reward
    #r = new_state[1] - state[1]
    reward_history = c(reward_history , r)
    action_history = c(action_history , act)
    #obs = MDP(state , act)
    if(t > 0){
      a = store_transition(a , old_post , r , post_state , done , ftn = Phi)
      if(i%%6 == 0){
        slot(a , "fixed_nn") = a_intermediaire 
      }
      l = learn(a)
      a = l[["object"]]
      cout = l[["cout"]]
      history = c(history , cout)
    }
    old_post = post_state
    state = new_state
    t = t + 1
    cat(sprintf("\r cout: %.6f | act: %.0f | time: %1.f | iter: %.0f | epsilon: %.5f"  , 
                cout , act , t , i , a@epsilon ))
  }
  state_final = state
  #r = state_final[1] - state_initial[1]
  actions_per_iterations = c(actions_per_iterations , action_history)
  reward_per_iterations = c(reward_per_iterations , sum(reward_history) )
  Cost_per_iterations = c(Cost_per_iterations , mean(history))
  setTxtProgressBar(pb , i)
}
close(pb)

par(mfrow = c(1 , 1))
plot(Cost_per_iterations , col = "blue" , type = "l" , lwd = 2 , 
     ylab = "cout par it?rations" , 
     xlab = "it?rations", main = "cout par it?rations")
index = seq(from = 1 , to = length(reward_per_iterations) , by = 50)
REWARD_HIST = NULL
VARIANCE = NULL
for(i in c(1:(length(index) - 1) ) ){
  rcp = reward_per_iterations[index[i] : index[i + 1]]
  # estimation statistiques
  #std = sd(rcp)
  analyse = t.test(rcp , conf.level = .95)
  
  deviation = c(analyse$conf.int[1] , analyse$conf.int[2])
  VARIANCE = cbind(VARIANCE , deviation)
  REWARD_HIST = c(REWARD_HIST , mean( rcp )  )
}


plot(REWARD_HIST, col = "red"  , type = "l" , lwd = 2 , 
     main = "recompense moyenne" ,
     ylab = "r?compense" ,
     xlab = "it?ratons",
     ylim = c(min(reward_per_iterations) , max(reward_per_iterations)))
for(i in 1:length(REWARD_HIST)){
  lines( c(i , i )  , VARIANCE[,i] , col = "blue" , lwd = 2 , type = "b")
}
legend(0 , -2 , 
       legend = c("recompense moyenne" , "intervalle de confiance") , 
          col = c("red" , "blue") , box.lwd = 3 , pch = 3)

hist(reward_per_iterations , breaks = 50)
barplot(table(actions_per_iterations)/length(actions_per_iterations)*100 ,
        col = "green" , main = "action par it?rations")
a@nn@parameters$b4
boxplot(a@nn@parameters$W3)

plot(reward_per_iterations , type = "l" , col = "blue")

v = function(x , y){
  return(forward(a@nn , c(1 , x , y , 1))$AL )
}

require(ggplot2)
graphe2 = function(h , t){
  x = seq(from = 0 , to = 10 , by = 1)
  y = seq(from = 0 , to = 10 , by = 1)
  VALUE = NULL
  VARIABLE = NULL
  for(i in x){
    for(j in y){
      VARIABLE = rbind(VARIABLE , c(i  , j))
      VALUE = c(VALUE , forward(a@nn , c(h , i , j , t))$AL)
    }
  }
  X = as.data.frame(cbind(VARIABLE , VALUE))
  names(X) = c("x" , "y" , "density")
  
  ggplot(data = X , aes(x = x , y = y , z = density)) + geom_contour_filled()
}
par(mfrow = c(2 , 3))
for(h in 0:1){
  for(t in 1:3){
    graphe2(h , t)
  }
}



require(plot3D)
scatter3D(X[ , 1] , X[ , 2] , X[ , 3])
Z = matrix(X[, 3] , nrow = 11 , byrow = F)
cols = hcl.colors(10 , "pink")
filled.contour(x , y, Z , col = cols , nlevels = 80 , frame.plot = TRUE , 
               main = paste("t:" , 1 , sep = " "))
image(Z)




x = seq(from = 0 , to = 10 , by  = 1)
y = seq(from = 0 , to = 10 , by  = 1)



graphe = function(h , t){
  slot(a , "epsilon") = 0
  VALUE1 = NULL
  VARIABLE1 = NULL
  for(i in x){
    for(j in y){
      VARIABLE1 = rbind(VARIABLE1 , c(i  , j))
      VALUE1 = c(VALUE1 , 
                 choose_action(a , c(h , i , j , t)  , MDP_Cancer2 , ftn = Phi)$act )
    }
  }
  M = matrix(VALUE1 , ncol = 11)
  image(matrix(VALUE1 , ncol = 11) , 
        col = hcl.colors(10, "YlOrRd", rev = TRUE),
        main = paste("t:" , t , "h:" , h , sep = " "))
  for(i in nrow(M)){
    for(j in nrow(M)){
      text(i/10 , j/10 , as.character(M[i , j]) , col = "black" , cex = .5)
    }
  }
  
}
par(mfrow = c(2 , 5))
for(h in 0:1){
  for(t in 1:5){
    graphe(h , t)
  }
}




X = cbind(VARIABLE , VALUE)
require(plot3D)
scatter3D(X[ , 1] , X[ , 2] , X[ , 3])
Z = matrix(X[, 3] , nrow = 11 , byrow = F)
cols = hcl.colors(10 , "pink")
filled.contour(x , y, Z , col = cols , nlevels = 80 , frame.plot = TRUE , 
               main = paste("t:" , 1 , sep = " "))


l = choose_action(a , state  , MDP_Cancer2 , ftn = Phi)
