# Execute the pinned CRAN fpc implementation on the exact archived candidate pools.
args <- commandArgs(trailingOnly=TRUE)
source(args[1])
root <- args[2]
out <- args[3]
res <- list()
for (folder in sort(list.dirs(root, recursive=FALSE, full.names=TRUE))) {
  d <- as.matrix(read.csv(file.path(folder,'distance.csv'),header=FALSE))
  z <- as.matrix(read.csv(file.path(folder,'labels.csv'),header=FALSE))
  meta <- read.csv(file.path(folder,'metadata.csv'))
  tryCatch({
    a <- cvnn(d, lapply(seq_len(nrow(z)), function(i) as.integer(z[i,])), k=5)
    res[[length(res)+1]] <- data.frame(dataset=meta$dataset,candidate_id=meta$candidate_id,CVNN_fpc_author=a$cvnnindex,sep=a$sep,comp=a$comp,status='ok')
  }, error=function(e) {
    res[[length(res)+1]] <<- data.frame(dataset=meta$dataset,candidate_id=meta$candidate_id,CVNN_fpc_author=NA,sep=NA,comp=NA,status=conditionMessage(e))
  })
  write.csv(do.call(rbind,res),out,row.names=FALSE)
}
