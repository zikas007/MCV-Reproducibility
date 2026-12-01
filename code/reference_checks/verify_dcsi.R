# Use the author's unmodified function from a pinned commit. No claim of a completed run.
args <- commandArgs(trailingOnly=TRUE)
if(length(args)!=3) stop('Usage: Rscript verify_dcsi.R author_source input_dir output_csv')
source(args[1])
# Author calc_DCSI implements global min-separation / max-bottleneck on the supplied core points.
# Call it on two-cluster subsets and average for the pairwise research configuration.
# For adaptive core selection, call author get_core_points independently within each cluster,
# shrinking minPts as in the archived Python implementation. Do not conflate this with default DCSI.
pair_mean <- function(D,z) {
  labs <- sort(unique(z)); pp <- combn(labs,2,simplify=FALSE)
  vals <- sapply(pp,function(p){keep <- z %in% p;calc_DCSI(D[keep,keep,drop=FALSE],z[keep])$DCSI})
  mean(vals)
}
check <- function(fun) {tryCatch({v <- fun();if(length(v)!=1 || !is.finite(v)) stop('nonfinite');list(value=v,status='ok')},error=function(e)list(value=NA_real_,status=conditionMessage(e)))}
rows <- list(); ix <- 0
for(f in sort(list.dirs(args[2],full.names=TRUE,recursive=FALSE))) {
  D <- as.matrix(read.csv(file.path(f,'distance.csv'),header=FALSE,check.names=FALSE)); Z <- as.matrix(read.csv(file.path(f,'labels.csv'),header=FALSE,check.names=FALSE)); meta <- read.csv(file.path(f,'metadata.csv'))
  for(i in seq_len(nrow(Z))) {
    z <- as.integer(Z[i,]); labs <- sort(unique(z))
    all <- check(function()pair_mean(D,z))
    adapted <- check(function(){
      core <- unlist(lapply(labs,function(c){idx<-which(z==c);mp<-min(5,floor((length(idx)-1)/2));idx[get_core_points(D[idx,idx,drop=FALSE],z[idx],minPts=mp)]}))
      if(!setequal(unique(z[core]),labs))stop('missing core cluster');pair_mean(D[core,core,drop=FALSE],z[core])
    })
    # Default author real-world code: do not extrapolate when 10 neighbours do not exist.
    default <- if(min(table(z))>10) check(function(){v<-calc_DCSI_RW(D,z,minPts=5);mean(v$pair_matrix,na.rm=TRUE)}) else list(value=NA_real_,status='ineligible_min_size_le_10')
    ix<-ix+1;rows[[ix]]<-data.frame(dataset=meta$dataset[i],candidate_id=meta$candidate_id[i],author_pair_all=all$value,all_status=all$status,author_pair_adapted=adapted$value,adapted_status=adapted$status,author_RW_default=default$value,default_status=default$status)
  }
  write.csv(do.call(rbind,rows),args[3],row.names=FALSE)
  message(f)
}
if(ix!=1807) stop('Expected 1807 external candidates; check source inputs')
