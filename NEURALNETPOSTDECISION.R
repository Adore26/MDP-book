setwd("~/PROJET MASTER ABY/code interessant")
source("NeuroneTest.R")

################NeuralNetwork Class#############################################

setClass("NeuralNetwork" , slots = list(
  layer_dims = "numeric",
  parameters = "list",
  hidden_layer_act = "list" , 
  output_layer_act = "character",
  learning_rate = "numeric",
  initialization = "character",
  optimizer = "character",
  velocity = "list",
  s = "list" , 
  beta = "numeric" , 
  beta1 = "numeric" , 
  beta2 = "numeric" , 
  epsilon = "numeric",
  t = "numeric",
  keep_prob = "numeric" , 
  lambd = "numeric" , 
  num_classes = "numeric"
))
NeuralNetwork = function(layer_dims = c(1 , 10 , 10 , 1) , 
                         parameters = initialize_params(c(1 , 10 , 10 , 1) , 
                                                        initialization = "He"),
                         hidden_layer_act = list("sigmoid" , "sigmoid"),
                         output_layer_act = "sigmoid" , 
                         learning_rate = .001,
                         initialization = "He" , 
                         optimizer = "adam" ,
                         velocity = list(), 
                         s  = list() , 
                         beta = 0.9,
                         beta1 = 0.99,
                         beta2 = 0.9,
                         epsilon = 1e-8,
                         t = 0 , 
                         keep_prob = 1 , 
                         lambd = 0 , 
                         num_classes = 0){
  parameters = initialize_params(layer_dims , initialization)
  if(optimizer == "momentum"){
    velocity = initialize_velocity(parameters)
  }
  else if(optimizer == "adam"){
    velocity = initialize_adam(parameters)[["V"]]
    s = initialize_adam(parameters)[["S"]]
  }
  return(new("NeuralNetwork" , layer_dims = layer_dims , 
             parameters = parameters ,
             hidden_layer_act = hidden_layer_act ,
             output_layer_act = output_layer_act , 
             learning_rate = learning_rate,
             initialization  = initialization,
             optimizer = optimizer , 
             velocity = velocity, 
             s = s , beta = beta , beta1 = beta1 , beta2 = beta2 , 
             epsilon  = epsilon, t = t , 
             keep_prob = keep_prob , lambd = lambd , num_classes = num_classes
  ))
}

forward  = function(object , ...){UseMethod("forward")}  
setMethod("forward" , 
          signature(object = "NeuralNetwork") ,
          function(object , X){
            AL_CACHES_DROP = forward_prop_Reg(X , 
                                              object@parameters , 
                                              object@hidden_layer_act , 
                                              object@output_layer_act , 
                                              object@keep_prob)
            return(AL_CACHES_DROP)
          }
)
backpropagation = function(object , ...){UseMethod("backpropagation")} 
setMethod("backpropagation" , 
          signature(object = "NeuralNetwork") ,
          function(object ,AL ,  X , Y  , 
                   caches , dropout_matrix){
            GRADIENTS = back_prop_Reg(AL , X , Y , num_classes = length(object@num_classes) , 
                                      caches , object@hidden_layer_act , 
                                      object@output_layer_act , object@keep_prob , 
                                      dropout_matrix , object@lambd)
          }
)
update = function(object , ...){UseMethod("update")}
setMethod("update" , 
          signature(object = "NeuralNetwork") ,
          function(object , gradients){
            if(object@optimier == "momentum"){
              liste = update_params_with_momentum(object@parameters , 
                                                  gradients , 
                                                  object@velocity , 
                                                  object@beta , 
                                                  object@learning_rate)
              object@parameters = liste[["parameters"]]
              object@velocity = liste[["Velocity"]]
              return(object)
            }
            else if(object@optimizer == "adam"){
              object@t = object@t + 1
              liste = update_params_with_adam(object@parameters , 
                                              gradients , 
                                              object@velocity , 
                                              object@s , 
                                              object@t , 
                                              object@beta1 , object@beta2 , 
                                              object@learning_rate , 
                                              object@epsilon)
              object@parameters = liste[["parameters"]]
              object@velocity = liste[["Velocity"]]
              object@s = liste[["S"]]
              return(object)
            }
          }
)
cost = function(object , ...){UseMethod("cost")}
setMethod("cost" , signature(object = "NeuralNetwork") , 
          function(object , AL , Y){
            return(compute_cost(AL , Y))
          }
)




########the Policy CLASS##############

###############normalize##############
normalize = function(x){
  MAX = apply(x , MARGIN = 1 , FUN = max)
  MIN = apply(x , MARGIN = 1 , FUN = min)
  n = (x - MIN)/(MAX - MIN)
  return(list(data = n , maximum = MAX , minimu = MIN))
}
###########MDP test############
MDP = function(state , a , p = .45){ #<>
  #if i got state =
  done = FALSE
  W = sample(x = c(0 , 1) , size = 1 , prob = c(1 - p , p))
  reward =  -a*state #log(a*state)
  post_state = state - state*a
  new_state = state + state*a*W - state*a*(1 - W)
  if( (new_state < 1.5) | (new_state > 100)){
    done = TRUE
  }
  return(list(
    post_state = post_state , 
    Reward = reward , 
    new_state = new_state , 
    done = done
  ) )
}

MDP2 = function(state , a , TIME = 10 ,  p = .45){ #<>
  #if i got state =
  done = FALSE
  W = sample(x = c(0 , 1) , size = 1 , prob = c(1 - p , p))
   #log(a*state)
  post_state = state[1] - state[1]*a
  reward = log(post_state)*((state[2] - 1)/TIME)
  new_state = state[1] + state[1]*a*W - state[1]*a*(1 - W)
  if( (new_state < 1.5) | (new_state > 100)  | state[2] + 1 > TIME){
    done = TRUE
  }
  return(list(
    post_state = c(post_state , state[2]) , 
    Reward = reward , 
    new_state = c(new_state , state[2] + 1) , 
    done = done
  ) )
}


MDP_DVD = function(Rt , xt , lmd = 30 , ps = 1.5 , pp = 1.){
  #browser()
  D_hat = rpois(1 , lambda = lmd)
  post_state = Rt[1] + xt
  new_state = Rt[1] + xt  - min(c(Rt[1] , D_hat))
  profit =  ps*min(c(Rt[1] , D_hat)) - pp*xt
  Esperance = ps*lmd*(ppois(Rt[1] , lmd) - dpois(0 , lmd)) + 
    ps*Rt[1]*(ppois(Rt[1] , lmd , lower.tail = FALSE ))
  reward = Esperance - xt*pp
  if( (Rt[2] + 1) > 48){
    done = TRUE
  }else{
    done = FALSE
  }
  return(list(
    post_state = c(post_state , Rt[2]) , 
    Reward = reward , 
    new_state = c(new_state , Rt[2] + 1) , 
    done = done,
    profit = profit
  ) )
}

binaire = function(x , i = 3){
  return(as.integer(intToBits(x))[c(1:i)])
}
Rew = function(phi , theta , m = 10 , n = 10 , d_phi = 3 , d_theta = 3 , weight = .5 ,
               NORMALIZE = 4){
  #NORMALIZE: range of the normaliszation
  #weight: importance of the tissue side effect wrt tumor progression 
  f = (m^(d_phi) - phi^(d_phi))*NORMALIZE/(m^(d_phi))  # normalize so that between 0 and normalize
  g = (n^(d_theta) - theta^(d_theta))*NORMALIZE/(n^(d_theta))
  return(weight*f + (1 - weight)*g)
}
#1: [1 , 0 , 0]   #M1
#2:  [0 , 1 , 0]  # M2
#4: [0 , 0 , 1]  #M3
# REMEMBER ONLY  1 2 AND 4 FOR ACT VARIABLE FOR NOW
MDP_Cancer2 = function(state , act , m = 10 , n = 10 , HORIZON = 6){
  #browser()
  #################TEST IF IT FIT THE STATE SPACE##########################
  if(act < 0 | act > 7){
    stop("l'action doit etre entre 0 et 7!!")
  }  # actin must be betwwen them
  if( all(state[1] != c(0 , 1) ) ){
    stop("histology is either 0 or 1")
  }  # hist history must be eiher 0 or 1
  ##################INITIALISATION##################################
  done = FALSE
  if(state[4] + 1 > HORIZON ){done = TRUE}
  M = binaire(act)  # ex: [0 , 1 , 1] means _use treatment M and M3
  names(M) = c(paste("M" , c(1:length(M)) , sep = "" ))
  ###############transition case####################
  if(M[["M1"]] == 1 & state[1] == 1){
    return(list(
      post_state = c(1 , state[-1]),
      Reward = -3 , 
      new_state = c(1 , m , n , state[4] + 1) , 
      done = TRUE
    ))
  } # death case: dierctly return
  if( (M[["M1"]] == 1 | M[["M2"]] == 1) ){
    if(state[2] == m){  #NORMAL TISSUE SIDE EFFECT
      phi_next = m
    }else{
      if( M[["M1"]] == 1 ){phi_next = sample(c(state[2] , state[2] + 1), prob = c(.4 , .6) , size = 1   )}
      else{phi_next =  sample(c(state[2] , state[2] + 1), prob = c(.6 , .4) , size = 1   ) }
      
    }
    if(state[3] == 0){  #TUMOR PROGRESSION
      theta_next = 0
    }else{
      if(M[["M1"]] == 1){theta_next = sample(c(state[3] - 1 , state[3]) , prob = c(.7 , .3) , size = 1)}
      else{theta_next = sample( c(state[3] - 1 , state[3]) , prob = c(.6 , .4) , size = 1  )}
    }
    if(M[["M1"]] == 1){h_next = 1}
    else{h_next = state[1]}
    new_state = c(h_next , phi_next , theta_next , state[4] + 1)
    post_state = c(h_next , state[2] , state[3] , state[4] + 1)
  }
  if(M[["M3"]] == 1){
    if(state[2] == 0){phi_next = 0}
    else{phi_next = sample(c(state[2] - 1 , state[2]) , prob = c(.6 , .4)  , size = 1)}
    if(state[3] == n){theta_next = n}
    else{theta_next = sample(c(state[3] , state[3] + 1) , prob = c(.3 , .7), size = 1)  }
    new_state = c(state[1] , phi_next , theta_next , state[4] + 1)
    post_state = c(state[1] , state[2] , state[3] , state[4] + 1)
  }
  ############REWARD FUNCTION###################
  reward = Rew(state[2] , state[3] , m = m , n = n , NORMALIZE = 1)
  return(list(
    post_state = post_state , 
    Reward = reward , 
    new_state = new_state , 
    done = done
  ))
}












##############Agent Class############################
setClass("Agent" , 
         slots = c(
           mem_size = "numeric",
           batch_size = "numeric",
           epsilon = "numeric",
           eps_dec = "numeric",
           eps_min = "numeric",
           gamma = "numeric",
           lr = "numeric",
           mem_count = "numeric" ,
           n_actions = "numeric", 
           old_post = "matrix", 
           reward_memory = "matrix" ,
           new_post_memory = "matrix" , 
           done_memory = "matrix" , 
           input_dims = "numeric" , 
           fixed_nn = "NeuralNetwork" , 
           nn = "NeuralNetwork" , 
           seuil = "numeric"
         ) )
Agent = function(mem_size = 100 , batch_size = 20 ,
                 epsilon = .8 , eps_dec = 1e-4 , eps_min = .01 , 
                 gamma = .9 , lr = .8 , mem_count = 0 , n_actions = 2 , 
                 old_post =  matrix(0 , ncol = 1 , nrow = 100), 
                 reward_memory = matrix(0 , ncol = 1 , nrow = 100) , 
                 new_post_memory = matrix(0 , ncol = 1 , nrow  = 100) , 
                 done_memory = matrix(FALSE , ncol = 1 , nrow = 100) , 
                 input_dims = 1 , 
                 fixed_nn = NeuralNetwork(c(1 , 200 , 200 , 1) , 
                                          hidden_layer_act = list("relu" , "relu"),
                                          output_layer_act = "linear" , 
                                          lambd = .2) , 
                 nn = NeuralNetwork(c(1 , 200 , 200 , 1) , 
                                    hidden_layer_act = list("relu" , "relu"),
                                    output_layer_act = "linear" , 
                                    lambd = .2) , 
                 seuil = 400
){
  mem_count = 0
  old_post = matrix(0 , ncol = mem_size , nrow = input_dims)
  reward_memory = matrix(0 , ncol = mem_size , nrow = 1)
  new_post_memory = matrix(0 , ncol = mem_size , nrow = input_dims)
  done_memory = matrix(0 , ncol = mem_size , nrow = 1) 
  return(new("Agent" , mem_size = mem_size , 
             batch_size = batch_size , epsilon = epsilon , 
             eps_dec = eps_dec , eps_min = eps_min , 
             gamma = gamma , lr = lr , mem_count = mem_count , 
             n_actions = n_actions , 
             old_post = old_post ,
             reward_memory = reward_memory , 
             new_post_memory = new_post_memory , 
             done_memory = done_memory , 
             input_dims = input_dims , 
             fixed_nn = fixed_nn , 
             nn = nn , 
             seuil = seuil))
}

store_transition = function(object , ...){UseMethod("store_transition")}
setMethod("store_transition" , 
          signature(object = "Agent") , 
          function(object , old_sx , reward , new_post_sx , done , ftn = function(x){return(x)}){
            mem_count = object@mem_count
            mem_size = object@mem_size
            index = (mem_count + 1)%%mem_size
            object@old_post[ , index] = ftn(old_sx)
            object@reward_memory[ , index] = reward
            object@new_post_memory[ , index] = ftn(new_post_sx)
            object@done_memory[ , index] = done
            object@mem_count = mem_count + 1
            return(object)
          })


choose_action = function(object , ...){UseMethod("choose_action")}
setMethod("choose_action" , 
          signature(object = "Agent") , 
          function(object , state , MDP , ftn = function(x){return(x)}){
            eps = object@epsilon
            actions = object@n_actions
            if(runif(1) < eps){
              act = sample(actions , 1 , prob = rep(1/length(actions) , length(actions)))
              obs = MDP(state , act)
              v.hat = Rew(state[2] , state[3]) + 
                object@gamma*(as.vector(forward(object@fixed_nn ,
                                                ftn(obs$post_state) )$AL ) )*(!obs$done)
              return(list(act = act ,
                          v.hat =  v.hat  , 
                          post_state = obs$post_state , 
                          new_state = obs$new_state , 
                          Reward = obs$Reward , 
                          done = obs$done , 
                          Reward = obs$Reward)  )
            }else{
              v.hat = -Inf
              act = NULL
              for(a in actions){# ne montre que le nb d'actions, pas l'action lui meme attention
                obs = MDP(state , a)
                #obs$new_state
                #v = state - a*state + object@Weights%*%matrix(c(state - a*state , 1) , ncol = 1)
                phi = state[2]
                theta = state[3]
                v =   Rew(phi , theta)    + 
                  object@gamma*(as.vector(forward(object@fixed_nn , 
                                                  ftn(obs$post_state) )$AL) )*(!obs$done)  # GAMMA HADINO!!!
                #probl?me n y reward anie apr?s ny zvtra haza iny e??
                # obs$Reward
                if(v > v.hat){
                  v.hat = v
                  act = a
                  post_state = obs$post_state
                  Reward = obs$Reward
                  done = obs$done
                  new_state = obs$new_state
                }
              }
              return(list(act = act ,
                          v.hat = v.hat ,
                          post_state = post_state ,
                          new_state = new_state,
                          Reward = Reward , 
                          done = done , Reward = Reward)  )  # retourne l'action, le nouvelle etat et la r?compense
            }
          }
)
learn = function(object , ...){UseMethod("learn")}
setMethod("learn" , 
          signature(object = "Agent"),
          function(object){
            if(object@mem_count < object@seuil){ #au lieu de batch_size utilise t
              return(list(object = object , cout = NULL) )
            }
            else{
              minimum = min(c(object@mem_count , object@mem_size)) # min ou max?
              batch = sample(minimum , size = object@batch_size , replace = FALSE)
              batch_index = c(1:(object@batch_size))
              old_post_batch =  object@old_post[ , batch]    # si unidimensionelle t(object@old_post[ , batch]) 
              # normalize(t(object@State_memory[ , batch]))$data 
              # transpose is used because when one dimensional state only
              # ti we have two or more, please erase the t() comand
              reward_batch = t(object@reward_memory[ , batch])
              new_post_batch = object@new_post_memory[ , batch]
              done_batch = t(object@done_memory[ , batch])
              
              ##############forward step###################
              l.nn = forward(object@nn , old_post_batch)
              AL = l.nn$AL
              Y = as.vector(reward_batch +
                              object@gamma*( forward(object@fixed_nn , new_post_batch)$AL )*(!done_batch) )
              grad = backpropagation(object@nn , AL = AL , X = old_post_batch , Y = Y ,
                                     l.nn$caches , l.nn$dropout_matrix)
              cout = cost(object@nn , AL , Y)
              object@nn = update(object@nn , grad)  # <>
              if(object@epsilon > object@eps_min){
                slot(object , "epsilon") = object@epsilon - object@eps_dec
              }
              else{
                slot(object , "epsilon") = object@eps_min
              }
              return(list(object = object , cout = cout)  )
            }
          }
)