# tools/g4r_env.sh: sourced by the scripts that read G4R_* settings. Before the rename to g4r they were Q4G_*, and an old
# name that is set still counts: it becomes its G4R_ name, unless that is set too.
for _v in $(env | sed -n 's/^Q4G_\([A-Za-z0-9_]*\)=.*/\1/p'); do
  eval "[ -n \"\${G4R_$_v+x}\" ] || export G4R_$_v=\"\$Q4G_$_v\""
done
unset _v
